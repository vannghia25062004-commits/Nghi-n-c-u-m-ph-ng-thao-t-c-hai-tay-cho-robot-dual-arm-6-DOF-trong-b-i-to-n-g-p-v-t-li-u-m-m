"""Vong kin: anh camera -> mang kieu BiFold -> diem kep/tha -> khung vai uoc luong -> planner + IK hien co -> gap trong MuJoCo -> cham diem.
   --mode net : planner dung khung vai do MANG uoc luong tu anh (khong dung 81 dinh that)
   --mode gt  : planner dung khung vai that (nhu he thong goc) de so sanh
   python closed_loop.py --mode net --n 10 --seed 77 --model ket_qua/bifold_net.pt --out cl_net.csv
Cung --seed va --n thi hai che do gap CUNG cac tu the vai. Thanh cong = sai so ca hai goc so voi dich ly tuong that < 40 mm."""
import argparse, csv, time, traceback, gc, os, numpy as np, torch, cv2
from bifold_common import *
from bifold_load import load_model
from fold_task import FoldTask, TaskParams, PlanError

ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='net', choices=['net', 'gt']); ap.add_argument('--n', type=int, default=10)
ap.add_argument('--seed', type=int, default=77); ap.add_argument('--model', default='ket_qua/bifold_net.pt'); ap.add_argument('--out', default='cl.csv')
ap.add_argument('--range', default='target', choices=['target', 'rl'], help='target: vung muc tieu dx +-5, dy +-10, yaw +-10; rl: POSE_RANGE cu')
ap.add_argument('--instr', default='0', help='huong gap 0..3 (vai xoay them 90*k do, cau lenh tuong ung) hoac rand'); ap.add_argument('--variant', type=int, default=0, help='cach dien dat cau lenh 0..3')
ap.add_argument('--part', default='0/1', help='k/m: chi chay cac tu the co chi so chia m du k (de chay song song)')
a = ap.parse_args()
k0, m0 = [int(x) for x in a.part.split('/')]
if a.mode == 'net':
    pred = load_model(a.model); A = pred.A
rng = np.random.default_rng(a.seed); poses = [(G.sample_pose_in(rng, G.TARGET_RANGE) if a.range == 'target' else G.sample_pose(rng)) for _ in range(a.n)]
for p in poses: p['k'] = int(rng.integers(4)) if a.instr == 'rand' else int(a.instr)
_P0 = TaskParams(cloth_yaw_deg=-4.0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); _P0.cloth_x += 0.03 + (G.BASE_X0 - G.FT_X0)
_t0 = FoldTask(_P0); HOME = {s: _t0.q_cur[s].copy() for s in 'lr'}; del _t0
rows = []
for i, p in enumerate(poses):
    if i % m0 != k0: continue
    row = dict(i=i, dx=p['dx'], dy=p['dy'], yaw=p['yaw'], k=p['k'], ok=False, reason=''); yawk = p['yaw'] + 90.0 * p['k']
    t0 = time.time()
    try:
        P = TaskParams(cloth_yaw_deg=yawk, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()})
        P.cloth_x += p['dx'] + (G.BASE_X0 - G.FT_X0); P.cloth_y += p['dy']
        task = FoldTask(P)
        v0 = task.verts(); fr_t = task.cloth_frame(v0); T_t = task._targets(v0, fr_t)
        if a.mode == 'net':
            cam = Cam(task)
            qsave = {s_: task.d.qpos[task.K.qadr[s_]].copy() for s_ in 'lr'}                 # camera chup luc hai tay o TU THE CHO CO DINH (nhu co-sim Simulink), sau do tra lai
            for s_ in 'lr': task.d.qpos[task.K.qadr[s_]] = HOME[s_]
            mujoco.mj_forward(task.m, task.d); img = cam.render()
            cv2.imwrite(os.path.splitext(a.out)[0] + '_anh%02d.png' % i, cv2.cvtColor(cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))   # anh mang nhin thay (de kiem tra khi sai)
            for s_ in 'lr': task.d.qpos[task.K.qadr[s_]] = qsave[s_]
            mujoco.mj_forward(task.m, task.d)
            Lg = labels_world(G.BASE_X0 + p['dx'], p['dy'], yawk); text = phrase_from_uv(cam.proj(np.c_[np.array([Lg['pick_l'], Lg['pick_r'], Lg['place_l'], Lg['place_r']]), np.full(4, Z_CLOTH)]), a.variant); row['text'] = text
            uv = pred.predict(img, text)
            xy = np.c_[uv, np.ones(4)] @ A
            cx, cy, yaw_e = pose_from_picks(xy[0], xy[1], xy[2], xy[3])
            th = np.radians(yaw_e); u = np.array([np.cos(th), np.sin(th)]); n = np.array([-np.sin(th), np.cos(th)]); c = np.array([cx, cy])
            fr_e = dict(theta=th, u=u, n=n, a0=c @ u - HALF, a1=c @ u + HALF, b0=c @ n - HALF, b1=c @ n + HALF)
            fr_e.update(b0_all=fr_e['b0'], b1_all=fr_e['b1'], a0_all=fr_e['a0'], a1_all=fr_e['a1'])
            task.cloth_frame = lambda v=None, fr_e=fr_e: fr_e
            row.update(est_dx=cx - G.BASE_X0, est_dy=cy, est_yaw=yaw_e, err_cx_mm=1000 * (cx - (G.BASE_X0 + p['dx'])), err_cy_mm=1000 * (cy - p['dy']), err_yaw=(yaw_e - yawk + 180) % 360 - 180,
                       pick_err_mm=1000 * max(np.linalg.norm(xy[0] - T_t['l']['xy']), np.linalg.norm(xy[1] - T_t['r']['xy'])))
        plan = task.plan_fold('fwd')
        task.run_plan(plan)
        v1 = task.verts()
        if np.isnan(v1).any(): raise RuntimeError('vai NaN')
        for s in 'lr':
            j = int(np.argmin(np.linalg.norm(v0[:, :2] - T_t[s]['xy'], axis=1)))
            row['err_%s_mm' % s] = 1000 * float(np.linalg.norm(v1[j, :2] - T_t[s]['xyt']))
        row['err_max_mm'] = max(row['err_l_mm'], row['err_r_mm']); row['ok'] = row['err_max_mm'] < 40.0
    except PlanError as e: row['reason'] = 'PlanError: ' + str(e)[:100]
    except Exception as e: row['reason'] = type(e).__name__ + ': ' + str(e)[:100]; traceback.print_exc()
    try: cam.rend.close()          # giai phong renderer cua tu the nay (tranh ro ri ngu canh GL giua cac tu the, nhat la tren Windows)
    except Exception: pass
    task = cam = None; gc.collect()
    row['wall_s'] = time.time() - t0; rows.append(row)
    print(a.mode, i, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('i', 'dx', 'dy', 'yaw', 'ok'), k))
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); [w.writerow(r) for r in rows]
print('Thanh cong %d/%d' % (sum(r['ok'] for r in rows), len(rows)))
