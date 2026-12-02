"""Kiem tra RL phoi hop voi VAI THAT (MuJoCo flex cloth): chay ke hoach cu va ke hoach RL tren cung tu the, so sanh loi gap, khe ho, mo-men.
python cloth_check.py --model models/ppo_s0.npz --refs 60,61,62 --out cloth_check.json
Can thu muc ../dean_yumi (fold_task.py ...)."""
import sys, os, json, argparse, copy, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dean_yumi')); sys.path.insert(0, os.path.join(HERE, '..', 'rl_gapvai'))
import numpy as np
import ppo_phoihop as P, env_phoihop as E
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='models/ppo_s0.npz'); ap.add_argument('--refs', default='60,61,62'); ap.add_argument('--out', default='cloth_check.json'); ap.add_argument('--scenario', default='fwd'); ap.add_argument('--policy', default='rl'); ap.add_argument('--rate', type=float, default=1.0); ap.add_argument('--cap', type=float, default=9.0); a = ap.parse_args()
os.chdir(os.path.join(HERE, '..', 'dean_yumi'))
from fold_task import FoldTask, TaskParams, DT
import gapvai_core as G
from ur_kin import SIDES
tr, te = P.load_refs(); refs = tr + te
env = E.DualEnv(refs, seed=0, xml=os.path.join(os.getcwd(), 'ur_scene.xml'), unit_cwd=os.getcwd()); ag = P.Agent(E.OBS_DIM, E.ACT_DIM); ag.load(os.path.join(HERE, a.model))


def make_task(ref):
    p = TaskParams(cloth_yaw_deg=float(ref['yaw']), flag=False); p.cloth_x += ref['dx'] + (G.BASE_X0 - G.FT_X0); p.cloth_y += ref['dy']
    return FoldTask(p)


def rl_plan(plan, ref):
    o = env.reset(ref=ref, scenario='fwd'); d = False
    while not d:
        if a.policy == 'const': act = {'l': (a.rate, 0.0, 0.0), 'r': (a.rate, 0.0, 0.0)}; o, r, d, info = env.step(None, act=act)
        else:
            u = ag.act(o, deterministic=True)[0]; c = env.decode(u); act = {s: (min(c[s][0], a.cap), c[s][1], c[s][2]) for s in SIDES}; o, r, d, info = env.step(None, act=act)
    n = min(len(env.hist['l']), len(env.hist['r']))
    new = dict(plan); new['Q'] = {s: np.array(env.hist[s][:n]) for s in SIDES}
    N0 = len(plan['Q']['l'])
    Gn, ph = {}, None
    for s in SIDES:
        f = np.clip(np.array(env.phih[s][:n]), 0, 1) * (N0 - 1)
        Gn[s] = np.interp(f, np.arange(N0), plan['G'][s])
    f = np.clip(np.array(env.phih['l'][:n]), 0, 1) * (N0 - 1)
    new['G'] = Gn; new['phases'] = [plan['phases'][int(round(x))] for x in f]
    evs = {}
    for (k, s), i in env.ev.items(): evs.setdefault(int(min(i, n - 2)), []).append(('grasp' if k == 'g' else 'release', s))
    new['events'] = evs
    qd = max(np.max(np.abs(np.diff(new['Q'][s], axis=0))) / DT for s in SIDES)
    new['check'] = dict(plan['check'], max_qd=float(qd))
    return new, info


def run(task, plan):
    tau = []; t0 = task.t_global
    task.run_plan(plan, callbacks=[lambda t, i: tau.append(np.concatenate([np.abs(t.d.actuator_force[t.act[s]]) for s in SIDES]))])
    m = task.evaluate_fold(plan, t0); T = np.array(tau)
    return dict(err_l_mm=m['err_l_mm'], err_r_mm=m['err_r_mm'], success=bool(m['success']), min_arm_clear_mm=m['min_arm_clear_mm'], T=m['plan_time_s'], tau_rms=float(np.sqrt(np.mean(T ** 2))), tau_peak=float(T.max()), track_rms_mm=m.get('track_rms_mm', float('nan')), nan=bool(np.isnan(task.verts()).any()))


out = []
for k in [int(x) for x in a.refs.split(',')]:
    ref = refs[k]; row = dict(ref=k, dx=float(ref['dx']), dy=float(ref['dy']), yaw=float(ref['yaw']))
    t = time.time()
    try:
        tk = make_task(ref); plan = tk.plan_fold('fwd'); row['old'] = run(tk, plan) if a.policy == 'rl' and a.cap > 8 else None
        tk2 = make_task(ref); plan2 = tk2.plan_fold('fwd'); new, info = rl_plan(plan2, ref); row['rl_kin'] = dict(complete=bool(info.get('complete')), min_clear_mm=1000 * info['min_clear'])
        row['rl'] = run(tk2, new)
    except Exception as e: row['error'] = f'{type(e).__name__}: {str(e)[:200]}'
    row['wall_s'] = time.time() - t; out.append(row); print(json.dumps(row), flush=True)
    json.dump(out, open(os.path.join(HERE, a.out), 'w'), indent=1)
