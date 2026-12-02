"""Tinh truoc tu the SAN SANG cua hai tay (giong fold_task.reset) tren luoi tu the vai trong BIFOLD_RANGE, de gen_data dat tay dung cho (tay che mot phan vai trong anh).
   python precompute_ready.py --part 0/2 --out ready_0.npz"""
import argparse, itertools, numpy as np
from bifold_common import *
from fold_task import FoldTask, TaskParams, SIDES, PlanError
ap = argparse.ArgumentParser(); ap.add_argument('--part', default='0/1'); ap.add_argument('--out', default='ready.npz'); ap.add_argument('--k', type=int, default=0, help='huong gap: vai xoay them 90*k do (cau lenh 0..3)'); ap.add_argument('--coarse', action='store_true', help='luoi thua 3x3x3'); a = ap.parse_args()
k0, m0 = [int(x) for x in a.part.split('/')]
R = G.BIFOLD_RANGE
nd = 3 if a.coarse else 5
grid = [(dx, dy, yw + 90.0 * a.k) for dx in np.linspace(*R['dx'], nd) for dy in np.linspace(*R['dy'], nd) for yw in np.linspace(*R['yaw'], 3) if G.pose_valid(dx, dy, yw)]
P = TaskParams(cloth_yaw_deg=0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); P.cloth_x += G.BASE_X0 - G.FT_X0
task = FoldTask(P)
out = dict(pose=[], ql=[], qr=[], Rl=[], Rr=[])
for i, (dx, dy, yw) in enumerate(grid):
    if i % m0 != k0: continue
    set_cloth(task, G.BASE_X0 + dx, dy, yw)
    try:
        v = task.verts(); fr = task.cloth_frame(v); T = task._targets(v, fr); res = {}
        for s in SIDES:
            xy, xyt = T[s]['xy'], T[s]['xyt']
            pts = [np.array([xy[0], xy[1], task.p.z_carry]), np.array([xy[0], xy[1], T[s]['zg']]), np.array([xy[0], xy[1], task.p.z_carry]),
                   np.array([xyt[0], xyt[1], task.p.z_carry]), np.array([xyt[0], xyt[1], T[s]['zr']])]
            Rd, score, q = task._choose_R(s, np.zeros(6), pts, fr['theta'])
            if score < 0: raise PlanError('khong co tu the san sang')
            res[s] = (q, Rd['near'], fr['theta'])
    except Exception as e:
        print(i, 'bo qua', (dx, dy, yw), str(e)[:60], flush=True); continue
    out['pose'].append([dx, dy, yw]); out['ql'].append(res['l'][0]); out['qr'].append(res['r'][0])
    out['Rl'].append(res['l'][1]); out['Rr'].append(res['r'][1]); out['th'] = res['l'][2]
    print(i, (round(dx, 3), round(dy, 3), yw), 'ok', flush=True)
np.savez(a.out, **{k: np.array(v) for k, v in out.items() if k != 'th'})
