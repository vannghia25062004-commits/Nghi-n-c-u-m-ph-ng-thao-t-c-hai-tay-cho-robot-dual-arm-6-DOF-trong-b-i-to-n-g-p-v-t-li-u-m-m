"""Huan luyen BiFold kieu bai goc (SigLIP + LoRA + Transformer, co CAU LENH tieng Anh).
   Colab:  python train_bifold_sig.py --train tr_a.npz tr_b.npz --val va_a.npz va_b.npz --epochs 40 --img 224 --out out_sig
   Thu nhanh tren CPU:  python train_bifold_sig.py ... --no-pretrained --epochs 1 --limit 64
Moi file .npz (tu gen_data.py --multi): img (N,120,160,3), uv (N,4,2) toa do pixel [gap_L, gap_R, tha_L, tha_R], xy (N,4,2) toa do ban (m), text (N) cau lenh."""
import argparse, json, time, os, numpy as np, torch, torch.nn.functional as F
from bifold_siglip import BiFoldSig, decode
ap = argparse.ArgumentParser()
ap.add_argument('--train', nargs='+'); ap.add_argument('--val', nargs='+'); ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--bs', type=int, default=24); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--img', type=int, default=224)
ap.add_argument('--sigma', type=float, default=3.0, help='do rong Gauss cua heatmap dich (pixel tren anh vao mang)')
ap.add_argument('--out', default='out_sig'); ap.add_argument('--no-pretrained', action='store_true'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--siglip', default='google/siglip-base-patch16-224')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(0); np.random.seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('thiet bi:', dev)
IW, IH = 160, 120

def load(fs):
    D = [np.load(f, allow_pickle=False) for f in fs]
    d = {k: np.concatenate([x[k] for x in D]) for k in ('img', 'uv', 'xy', 'text')}
    if a.limit: d = {k: v[:a.limit] for k, v in d.items()}
    return d
tr, va = load(a.train), load(a.val)
print('train', len(tr['img']), 'val', len(va['img']), '| cau lenh khac nhau:', len(set(tr['text'].tolist())))
X = np.c_[tr['uv'].reshape(-1, 2), np.ones(len(tr['uv']) * 4)]; A, *_ = np.linalg.lstsq(X, tr['xy'].reshape(-1, 2), rcond=None)   # pixel -> toa do ban
print('mm/px ~ %.2f' % (1000 * np.hypot(*A[0])))

net = BiFoldSig(pretrained=not a.no_pretrained, img=a.img, siglip=a.siglip).to(dev)
print('tham so huan luyen %.1f M / tong %.1f M, LoRA %d lop' % (sum(p.numel() for p in net.trainable()) / 1e6, sum(p.numel() for p in net.parameters()) / 1e6, net.n_lora))
opt = torch.optim.AdamW(net.trainable(), a.lr, weight_decay=1e-4)
steps = a.epochs * (len(tr['img']) // a.bs + 1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr * 3, total_steps=steps, pct_start=0.1)
scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
Xtr = torch.tensor(tr['img']).permute(0, 3, 1, 2); Xva = torch.tensor(va['img']).permute(0, 3, 1, 2)
sx, sy = a.img / IW, a.img / IH

def prep(x): return F.interpolate(x.float().div(255).to(dev), size=(a.img, a.img), mode='bilinear', align_corners=False)
def heat(uv):                                                       # N,4,2 (pixel anh goc) -> N,4,img,img
    u = torch.tensor(uv[..., 0] * sx, dtype=torch.float32)[..., None, None]; v = torch.tensor(uv[..., 1] * sy, dtype=torch.float32)[..., None, None]
    ys, xs = torch.meshgrid(torch.arange(a.img), torch.arange(a.img), indexing='ij')
    h = torch.exp(-((xs[None, None] - u) ** 2 + (ys[None, None] - v) ** 2) / (2 * a.sigma ** 2))
    return h / h.sum((-1, -2), keepdim=True)

def evaluate():
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xva), 16):
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
                lg = net(prep(Xva[i:i + 16]), va['text'][i:i + 16].tolist())
            P.append(decode(lg.float().cpu()))
    P = torch.cat(P).numpy(); P[..., 0] /= sx; P[..., 1] /= sy                           # ve toa do anh 160x120
    xy = np.c_[P.reshape(-1, 2), np.ones(len(P) * 4)] @ A
    return P, 1000 * np.linalg.norm(xy.reshape(-1, 4, 2) - va['xy'], axis=-1)

hist = []; t0 = time.time()
for ep in range(a.epochs):
    net.train(); perm = np.random.permutation(len(Xtr)); tl = 0
    for i in range(0, len(perm), a.bs):
        b = perm[i:i + a.bs]; x = prep(Xtr[b])
        x = (x * torch.empty(len(b), 1, 1, 1, device=dev).uniform_(0.85, 1.15) + torch.empty(len(b), 1, 1, 1, device=dev).uniform_(-0.05, 0.05)).clamp(0, 1)
        tgt = heat(tr['uv'][b]).to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == 'cuda')):
            lg = net(x, tr['text'][b].tolist())
        loss = -(tgt.flatten(2) * F.log_softmax(lg.float().flatten(2), -1)).sum(-1).mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item() * len(b)
    msg = 'ep %d loss %.3f (%.0f s)' % (ep + 1, tl / len(perm), time.time() - t0)
    if ep % 4 == 3 or ep == a.epochs - 1:
        _, err = evaluate(); hist.append((ep + 1, tl / len(perm), float(err.mean()))); msg += '  val sai so TB %.1f mm' % err.mean()
        torch.save(dict(state={k: v for k, v in net.state_dict().items() if any(t in k for t in ('lora', '.A.', '.B.', 'pv', 'pt', 'pos', 'typ', 'fuse', 'dec'))},
                        A=A, img=a.img, siglip=a.siglip), os.path.join(a.out, 'bifold_sig.pt'))
    print(msg, flush=True)
P, err = evaluate()
names = ['gap_L', 'gap_R', 'tha_L', 'tha_R']; per_text = {}
for t in sorted(set(va['text'].tolist())): per_text[t] = float(err[va['text'] == t].mean())
met = dict(n_val=len(err), mean_mm=float(err.mean()), median_mm=float(np.median(err)), p95_mm=float(np.percentile(err, 95)), max_mm=float(err.max()),
           within15=float((err < 15).mean()), within40=float((err < 40).mean()), per_point_mm={n: float(err[:, i].mean()) for i, n in enumerate(names)}, per_instruction_mm=per_text, history=hist)
json.dump(met, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1, ensure_ascii=False); print(json.dumps({k: v for k, v in met.items() if k != 'per_instruction_mm'}, indent=1))
