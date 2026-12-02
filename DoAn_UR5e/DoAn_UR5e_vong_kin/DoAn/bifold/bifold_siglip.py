"""BiFold kieu BAI GOC (arXiv 2501.16458): SigLIP (dong bang) + LoRA + Transformer 8 khoi + giai ma tich chap -> 4 heatmap.
Dau vao : anh RGB + cau lenh tieng Anh (vd 'fold the cloth from the bottom edge to the top edge'), tuy chon <= 3 anh lich su.
Dau ra  : 4 heatmap (gap trai, gap phai, tha trai, tha phai) kich thuoc IMG x IMG.
Bai goc : anh 384 (hai tay), LoRA hang 8, alpha 32, dropout 0.01 tren query/value cua SigLIP; Transformer 8 khoi, 16 dau; Adam 1e-4, batch 24, 100 epoch.
Khac bai goc (ghi ro trong bao cao): bo phan mat na phan doan (cloth mask), du lieu la anh MuJoCo cua ta chu khong phai VR-Folding.

Dung:  net = BiFoldSig(pretrained=True)      # can tai SigLIP tu HuggingFace (Colab); pretrained=False de thu nhanh (ngau nhien)
       logits = net(img01, texts)            # img01: B,3,H,W trong [0,1]; texts: list[str] (B)
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from transformers import SiglipConfig, SiglipModel, AutoTokenizer

SIGLIP = 'google/siglip-base-patch16-224'


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B(A(dropout(x))), W dong bang."""
    def __init__(self, base: nn.Linear, r=8, alpha=32, dropout=0.01):
        super().__init__()
        self.base = base; self.r = r; self.scale = alpha / r; self.drop = nn.Dropout(dropout)
        self.A = nn.Linear(base.in_features, r, bias=False); self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)); nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(self.drop(x)))


def add_lora(module, r=8, alpha=32, dropout=0.01, targets=('q_proj', 'v_proj')):
    n = 0
    for name, ch in list(module.named_children()):
        if isinstance(ch, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(ch, r, alpha, dropout)); n += 1
        else:
            n += add_lora(ch, r, alpha, dropout, targets)
    return n


class SimpleTokenizer:
    """Du phong khi khong tai duoc tokenizer SigLIP (chi de thu o may khong co mang): bam tu -> id."""
    def __init__(self, vocab=32000, L=16): self.v, self.L = vocab, L
    def __call__(self, texts):
        ids = torch.zeros(len(texts), self.L, dtype=torch.long)
        for i, t in enumerate(texts):
            for j, w in enumerate(t.lower().replace(',', ' ').split()[:self.L]): ids[i, j] = 2 + (sum(ord(c) * (k + 7) for k, c in enumerate(w)) % (self.v - 2))
        return ids


class BiFoldSig(nn.Module):
    def __init__(self, pretrained=True, img=224, d=512, depth=8, heads=16, lora_r=8, n_hist=0, text_len=16, siglip=SIGLIP):
        super().__init__()
        self.img, self.n_hist, self.text_len = img, n_hist, text_len
        if pretrained:
            sg = SiglipModel.from_pretrained(siglip); self.tok = AutoTokenizer.from_pretrained(siglip)
        else:
            cfg = SiglipConfig()    # cau hinh mac dinh = kich thuoc 'base' nhung trong so ngau nhien (chi de thu)
            sg = SiglipModel(cfg); self.tok = None
        self.vis, self.txt = sg.vision_model, sg.text_model
        for p in sg.parameters(): p.requires_grad = False                    # SigLIP dong bang
        self.n_lora = add_lora(self.vis, lora_r) + add_lora(self.txt, lora_r)
        self.fb_tok = SimpleTokenizer(L=text_len)
        hv, ht = self.vis.config.hidden_size, self.txt.config.hidden_size
        self.pv, self.pt = nn.Linear(hv, d), nn.Linear(ht, d)
        g = img // self.vis.config.patch_size; self.g = g
        self.pos = nn.Parameter(torch.zeros(1, (1 + n_hist) * g * g, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.typ = nn.Parameter(torch.zeros(3, d)); nn.init.trunc_normal_(self.typ, std=0.02)   # anh hien tai / lich su / van ban
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
        self.fuse = nn.TransformerEncoder(layer, depth)
        up = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())
        self.dec = nn.Sequential(up(d, 256), up(256, 128), up(128, 64), up(64, 32), nn.Conv2d(32, 4, 1))   # x16 = patch 16

    def tokenize(self, texts, device):
        if self.tok is not None:
            t = self.tok(list(texts), padding='max_length', truncation=True, max_length=self.text_len, return_tensors='pt')
            return t['input_ids'].to(device)
        return self.fb_tok(list(texts)).to(device)

    def encode_img(self, x):
        x = (x - 0.5) / 0.5                                                   # chuan hoa kieu SigLIP
        if x.shape[-1] != self.img or x.shape[-2] != self.img: x = F.interpolate(x, size=(self.img, self.img), mode='bilinear', align_corners=False)
        h = self.vis(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
        return self.pv(h)

    def forward(self, x, texts, hist=None):
        B = x.shape[0]; dev = x.device
        tv = self.encode_img(x) + self.pos[:, :self.g * self.g] + self.typ[0]
        seq = [tv]
        if self.n_hist and hist is not None:                                   # hist: B,n_hist,3,H,W (o trong = 0)
            for k in range(self.n_hist):
                seq.append(self.encode_img(hist[:, k]) + self.pos[:, (k + 1) * self.g * self.g:(k + 2) * self.g * self.g] + self.typ[1])
        ids = self.tokenize(texts, dev)
        tt = self.pt(self.txt(input_ids=ids).last_hidden_state) + self.typ[2]
        seq.append(tt)
        z = self.fuse(torch.cat(seq, 1))[:, :self.g * self.g]                  # chi lay token anh hien tai
        z = z.transpose(1, 2).reshape(B, -1, self.g, self.g)
        return self.dec(z)                                                     # B,4,img,img

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]


def decode(logits, win=3):
    """Giong bifold_net.decode: argmax + trung binh co trong so cua cua so (2*win+1)^2 -> (B,4,2) toa do (u,v) tren anh logits."""
    B, K, H, W = logits.shape
    p = F.softmax(logits.flatten(2), -1).view(B, K, H, W)
    idx = p.flatten(2).argmax(-1); iy, ix = idx // W, idx % W
    out = torch.zeros(B, K, 2)
    for b in range(B):
        for k in range(K):
            y0, y1 = max(0, iy[b, k] - win), min(H, iy[b, k] + win + 1); x0, x1 = max(0, ix[b, k] - win), min(W, ix[b, k] + win + 1)
            w = p[b, k, y0:y1, x0:x1]; ys, xs = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing='ij')
            s = w.sum(); out[b, k, 0] = (w * xs).sum() / s; out[b, k, 1] = (w * ys).sum() / s
    return out


if __name__ == '__main__':
    net = BiFoldSig(pretrained=False, img=224)
    n_all = sum(p.numel() for p in net.parameters()); n_tr = sum(p.numel() for p in net.trainable())
    print('tham so tong %.1f M, huan luyen (LoRA + fusion + decoder) %.1f M, LoRA chen vao %d lop' % (n_all / 1e6, n_tr / 1e6, net.n_lora))
    x = torch.rand(2, 3, 224, 224); y = net(x, ['fold the cloth from the bottom edge to the top edge', 'fold left to right'])
    print(y.shape, decode(y.detach()).shape)
