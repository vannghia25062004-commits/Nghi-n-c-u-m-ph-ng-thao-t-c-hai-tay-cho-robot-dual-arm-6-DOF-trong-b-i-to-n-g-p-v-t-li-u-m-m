"""Sinh duong tham chieu TCP (vi tri + huong) cua hai tay tu planner hien co cho nhieu tu the vai."""
import sys, os, time
sys.path.insert(0, '/home/claude/rl/dean_yumi'); sys.path.insert(0, '/home/claude/rl/rl_gapvai')
os.chdir('/home/claude/rl/dean_yumi')
import numpy as np
from fold_task import FoldTask, TaskParams, PlanError, DT
import gapvai_core as G

seed = int(sys.argv[1]); N = int(sys.argv[2]); out = sys.argv[3]
rng = np.random.default_rng(seed); refs = []
for n in range(N):
    dx = rng.uniform(-0.05, 0.05); dy = rng.uniform(-0.10, 0.10); yw = rng.choice([0, 90, 180, -90]) + rng.uniform(-10, 10)
    try:
        P = TaskParams(cloth_yaw_deg=yw, flag=False); P.cloth_x += dx + (G.BASE_X0 - G.FT_X0); P.cloth_y += dy
        task = FoldTask(P); plan = task.plan_fold('fwd'); K = task.K
        d = dict(dx=dx, dy=dy, yaw=yw, Q={}, p={}, R={})
        for s in 'lr':
            Q = np.asarray(plan['Q'][s]); d['Q'][s] = Q
            fk = [K.fk(s, q) for q in Q]
            d['p'][s] = np.array([a for a, b in fk]); d['R'][s] = np.array([b for a, b in fk])
        d['gi'] = [i for i, e in plan['events'].items() if e[0][0] == 'grasp'][0]
        d['ri'] = [i for i, e in plan['events'].items() if e[0][0] == 'release'][0]
        refs.append(d)
    except Exception as e:
        print('fail', n, str(e)[:80], flush=True)
np.save(out, np.array(refs, dtype=object), allow_pickle=True)
print('saved', len(refs), flush=True)
