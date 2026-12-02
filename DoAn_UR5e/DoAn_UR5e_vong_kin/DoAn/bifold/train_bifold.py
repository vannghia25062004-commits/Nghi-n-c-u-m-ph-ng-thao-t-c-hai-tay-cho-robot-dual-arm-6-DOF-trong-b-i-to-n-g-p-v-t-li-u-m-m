"""Huan luyen mang kieu BiFold.   python train_bifold.py --train tr_a.npz tr_b.npz --val va_a.npz va_b.npz --epochs 40 --out bifold_out"""
import argparse, json, time, os, numpy as np, torch, torch.nn.functional as F
from bifold_net import *
ap = argparse.ArgumentParser(); ap.add_argument('--train', nargs='+'); ap.add_argument('--val', nargs='+')
ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--out', default='bifold_out'); ap.add_argument('--cond', action='store_true', help='mang co dieu kien theo huong gap (doc tu cot text)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(2); torch.manual_seed(0)
def load(fs):
    D = [np.load(f) for f in fs]; return {k: np.concatenate([d[k] for d in D]) for k in ('img', 'uv', 'xy', 'pose', 'text')}
tr, va = load(a.train), load(a.val)
print('train', len(tr['img']), 'val', len(va['img']))
# phep affine pixel -> toa do ban (camera nhin thang xuong): xy = [u v 1] @ A
X = np.c_[tr['uv'].reshape(-1, 2), np.ones(len(tr['uv']) * 4)]; A, *_ = np.linalg.lstsq(X, tr['xy'].reshape(-1, 2), rcond=None)
print('mm/px ~ %.2f' % (1000 * np.hypot(*A[0])))
def heat(uv):                                              # N,4,2 -> N,4,H,W (Gauss chuan hoa)
    ys, xs = np.mgrid[0:IMG_H, 0:IMG_W]
    h = np.exp(-((xs[None, None] - uv[..., 0, None, None]) ** 2 + (ys[None, None] - uv[..., 1, None, None]) ** 2) / (2 * 2.0 ** 2))
    return (h / h.sum((-1, -2), keepdims=True)).astype(np.float32)
from bifold_load import dir_of_text
tr['cls'] = np.array([dir_of_text(t) for t in tr['text']]); va['cls'] = np.array([dir_of_text(t) for t in va['text']]); Ctr, Cva = torch.tensor(tr['cls']), torch.tensor(va['cls'])
net = BiFoldNet(ncls=4 if a.cond else 0); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * (len(tr['img']) // a.bs + 1))
Xtr = torch.tensor(tr['img']).permute(0, 3, 1, 2).float() / 255; Xva = torch.tensor(va['img']).permute(0, 3, 1, 2).float() / 255
def evaluate():
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xva), 64): P.append(decode(net(Xva[i:i + 64], Cva[i:i + 64]) if a.cond else net(Xva[i:i + 64])))
    P = torch.cat(P).numpy(); xy = np.c_[P.reshape(-1, 2), np.ones(len(P) * 4)] @ A
    err = 1000 * np.linalg.norm(xy.reshape(-1, 4, 2) - va['xy'], axis=-1)   # mm, N x 4
    return P, err
hist = []; t0 = time.time()
for ep in range(a.epochs):
    net.train(); perm = np.random.permutation(len(Xtr)); tl = 0
    for i in range(0, len(perm), a.bs):
        b = perm[i:i + a.bs]; x = Xtr[b]
        x = (x * torch.empty(len(b), 1, 1, 1).uniform_(0.85, 1.15) + torch.empty(len(b), 1, 1, 1).uniform_(-0.05, 0.05)).clamp(0, 1)   # nhieu sang
        tgt = torch.tensor(heat(tr['uv'][b]))
        lg = net(x, Ctr[b]) if a.cond else net(x); loss = -(tgt.flatten(2) * F.log_softmax(lg.flatten(2), -1)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
    if ep % 4 == 3 or ep == a.epochs - 1:
        _, err = evaluate(); hist.append((ep + 1, tl / len(perm), float(err.mean())))
        print('ep %d loss %.3f  val sai so TB %.1f mm  (%.0f s)' % (ep + 1, tl / len(perm), err.mean(), time.time() - t0), flush=True)
    else: print('ep %d loss %.3f' % (ep + 1, tl / len(perm)), flush=True)
P, err = evaluate()
names = ['pick_l', 'pick_r', 'place_l', 'place_r']
res = {n: dict(mean_mm=float(err[:, k].mean()), median_mm=float(np.median(err[:, k])), p95_mm=float(np.percentile(err[:, k], 95)),
               within15=float((err[:, k] < 15).mean()), within40=float((err[:, k] < 40).mean())) for k, n in enumerate(names)}
res['all'] = dict(mean_mm=float(err.mean()), median_mm=float(np.median(err)), p95_mm=float(np.percentile(err, 95)), within15=float((err < 15).mean()), within40=float((err < 40).mean()))
json.dump(dict(metrics=res, hist=hist, n_train=len(Xtr), n_val=len(Xva), A=A.tolist()), open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
torch.save(dict(state=net.state_dict(), A=A, ncls=4 if a.cond else 0), os.path.join(a.out, 'bifold_net.pt'))
print(json.dumps(res['all'], indent=1))
# hinh minh hoa
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 4, figsize=(17, 6.5))
for j, i in enumerate(np.linspace(0, len(Xva) - 1, 4).astype(int)):
    ax[0, j].imshow(va['img'][i]); ax[0, j].axis('off'); ax[0, j].set_title('mau %d' % i)
    for k, (c, mk) in enumerate(zip(['lime', 'cyan', 'orange', 'magenta'], ['o', 'o', 's', 's'])):
        ax[0, j].plot(*va['uv'][i, k], mk, mfc='none', mec=c, ms=12, mew=2); ax[0, j].plot(*P[i, k], 'x', c=c, ms=9, mew=2)
    with torch.no_grad(): hm = F.softmax((net.eval()(Xva[i:i + 1], Cva[i:i + 1]) if a.cond else net.eval()(Xva[i:i + 1])).flatten(2), -1).reshape(4, IMG_H, IMG_W).sum(0).numpy()
    ax[1, j].imshow(hm, cmap='magma'); ax[1, j].axis('off'); ax[1, j].set_title('tong 4 heatmap du doan')
fig.suptitle('Vong tron = nhan that, dau x = du doan (lime/cyan: pick trai/phai; cam/tim: place trai/phai)')
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'du_doan.png'), dpi=110)
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.hist(err.flatten(), bins=40); ax.set_xlabel('sai so diem pick/place (mm)'); ax.set_ylabel('so mau'); fig.tight_layout(); fig.savefig(os.path.join(a.out, 'sai_so_hist.png'), dpi=110)
