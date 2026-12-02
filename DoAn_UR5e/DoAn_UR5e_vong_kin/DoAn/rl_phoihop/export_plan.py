"""Chinh sach RL SINH KE HOACH: chay 1 luot khong co kiem tra capsule, xuat quy dao khop ql/qr (dt=0.02 s) ra plan_rl.mat/csv.
python export_plan.py --model models/ppo_s0.npz --ref 61 --scenario fwd --out plan_rl_fwd
Cac truong cua vai (verts0, c_l...) lay tu make_plan.build_plan cho cung tu the (dx,dy,yaw) de chay duoc voi co-sim hien co."""
import sys, os, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, ppo_phoihop as P, env_phoihop as E
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='models/ppo_s0.npz'); ap.add_argument('--ref', type=int, default=60)
ap.add_argument('--scenario', default='fwd'); ap.add_argument('--out', default='plan_rl'); a = ap.parse_args()
tr, te = P.load_refs(); refs = tr + te; ref = refs[a.ref]
env = E.DualEnv(refs, seed=0); ag = P.Agent(E.OBS_DIM, E.ACT_DIM); ag.load(os.path.join(HERE, a.model))
o = env.reset(ref=ref, scenario=a.scenario); d = False
while not d: o, r, d, info = env.step(ag.act(o, deterministic=True)[0])
n = min(len(env.hist['l']), len(env.hist['r']))
ql = np.array(env.hist['l'][:n]); qr = np.array(env.hist['r'][:n]); t = np.arange(n) * (E.DT_C / E.NSUB)
g = {s: np.zeros(n) for s in 'lr'}
for s in 'lr':
    if ('g', s) in env.ev and ('r', s) in env.ev: g[s][env.ev[('g', s)]:env.ev[('r', s)]] = 1.0
pl = np.array([env.K.fk('l', q)[0] for q in ql]); pr = np.array([env.K.fk('r', q)[0] for q in qr])
out = dict(t=t, ql=ql, qr=qr, pl=pl, pr=pr, gl=g['l'], gr=g['r'], info=info, dx=ref['dx'], dy=ref['dy'], yaw=ref['yaw'])
np.save(os.path.join(HERE, a.out + '.npy'), np.array([out], dtype=object), allow_pickle=True)
M = np.column_stack([t, ql, qr, pl, pr, g['l'], g['r']])
np.savetxt(os.path.join(HERE, a.out + '.csv'), M, delimiter=',', fmt='%.8f', comments='', header='t,ql1..ql6,qr1..qr6,plx,ply,plz,prx,pry,prz,gl,gr')
print('T=%.1fs mau=%d complete=%s min_clear=%.0f mm err=%.1f mm  yaw=%.0f dx=%.3f dy=%.3f' % (t[-1], n, info.get('complete'), 1000 * info['min_clear'], 1000 * info['max_err'], ref['yaw'], ref['dx'], ref['dy']))
