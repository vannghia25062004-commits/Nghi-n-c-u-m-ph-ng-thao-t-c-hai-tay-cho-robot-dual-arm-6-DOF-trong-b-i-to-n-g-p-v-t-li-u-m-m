"""Mang kieu BiFold (ban nho, tu huan luyen): anh RGB camera tren ban -> 4 heatmap (pick trai, pick phai, place trai, place phai).
BiFold goc: SigLIP + Transformer da phuong thuc + giai ma tich chap, co cau lenh ngon ngu. O day: encoder-decoder tich chap (U-Net nho) co kenh toa do,
khong co ngon ngu (chi gap doi), du nhe de huan luyen tren CPU."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
IMG_W, IMG_H = 160, 120

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class BiFoldNet(nn.Module):
    def __init__(self, c=24, ncls=0):
        super().__init__(); self.ncls = ncls      # ncls>0: them ncls kenh one-hot = huong gap (up/down/left/right)
        self.stem = nn.Sequential(nn.Conv2d(5 + ncls, c, 3, stride=2, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True))   # 160x120 -> 80x60 (nhanh hon tren CPU)
        self.e1 = block(c, c); self.e2 = block(c, 2 * c); self.e3 = block(2 * c, 4 * c); self.e4 = block(4 * c, 4 * c)
        self.d3 = block(8 * c, 2 * c); self.d2 = block(4 * c, c); self.d1 = block(2 * c, c)
        self.out = nn.Conv2d(c, 4, 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, IMG_H), torch.linspace(-1, 1, IMG_W), indexing='ij')
        self.register_buffer('coord', torch.stack([xs, ys])[None])
    def forward(self, x, cls=None):                      # x: B,3,H,W in [0,1]; cls: B (so nguyen 0..ncls-1) neu ncls>0
        x = torch.cat([x - 0.5, self.coord.expand(x.shape[0], -1, -1, -1)], 1)
        if self.ncls: x = torch.cat([x, F.one_hot(cls, self.ncls).float()[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])], 1)
        e1 = self.e1(self.stem(x)); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        d3 = self.d3(torch.cat([up(e4, e3), e3], 1)); d2 = self.d2(torch.cat([up(d3, e2), e2], 1)); d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return F.interpolate(self.out(d1), size=(IMG_H, IMG_W), mode='bilinear', align_corners=False)   # B,4,H,W (logits)

def decode(logits, win=3):
    """Dinh heatmap + trung binh co trong so quanh dinh (sub-pixel). Tra ve B,4,2 (u,v) theo pixel anh nho."""
    B, K, H, W = logits.shape
    p = F.softmax(logits.reshape(B, K, -1), -1).reshape(B, K, H, W)
    idx = p.reshape(B, K, -1).argmax(-1); v0 = idx // W; u0 = idx % W
    out = torch.zeros(B, K, 2)
    ys, xs = torch.arange(H), torch.arange(W)
    for b in range(B):
        for k in range(K):
            y0, x0 = int(v0[b, k]), int(u0[b, k])
            ya, yb, xa, xb = max(0, y0 - win), min(H, y0 + win + 1), max(0, x0 - win), min(W, x0 + win + 1)
            w = p[b, k, ya:yb, xa:xb]; w = w / w.sum()
            out[b, k, 0] = (w.sum(0) * xs[xa:xb]).sum(); out[b, k, 1] = (w.sum(1) * ys[ya:yb]).sum()
    return out
