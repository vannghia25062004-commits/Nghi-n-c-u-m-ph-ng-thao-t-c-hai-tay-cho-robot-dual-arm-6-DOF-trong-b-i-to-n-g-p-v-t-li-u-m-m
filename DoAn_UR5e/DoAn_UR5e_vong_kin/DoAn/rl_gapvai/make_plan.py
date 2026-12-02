"""Tao ke hoach gap (plan_half.mat, plan_half.csv) + canh 'cloth_cosim.xml' cho mo hinh Simulink + MuJoCo tu:
  - vi tri vai (dx, dy, yaw), va
  - bo tham so: mac dinh, tu dong dong lenh (--inset-a ...), hoac do CHINH SACH RL chon (--model).

Thay cho export_plan.py cu (khong co buoc ra .mat, duong dan co dinh).

Vi du:
  python make_plan.py --dx -0.02 --dy 0.01 --yaw -2 --out plans/vitri1
  python make_plan.py --dx -0.02 --dy 0.01 --yaw -2 --model models/sac_surrogate.zip --out plans/vitri1_rl

Dau ra trong thu muc --out:
  plan_half.mat     goc khop 2 tay, TCP, co gap/tha, c_l/c_r (vi tri hat), dinh dich, ...  (cung dinh dang file cu)
  plan_half.csv     (de doi chieu)
  cloth_cosim.xml   vai dat DUNG vi tri/goc xoay do + 2 hat dung vi tri moi (de MuJoCo trong co-sim trung voi ke hoach)
  info.json         tham so, vi tri, thoi gian ke hoach

CACH DUNG VOI SIMULINK (quan trong): chep ca 3 file plan_half.mat, plan_half.csv, cloth_cosim.xml vao thu muc cosim (de len file cu),
roi chay lai bang giao_dien_vuong (build_cosim_vuong ghi lai c_bead vao .slx moi lan chay)."""
import os
import sys
import json
import argparse
import re
import numpy as np

import gapvai_core as G


def build_plan(dx, dy, yaw, params=None):
    """Lap ke hoach (khong chay mo phong vat ly cua vai). Tra ve dict cac mang de luu."""
    from fold_task import FoldTask, TaskParams, DT
    from ur_kin import SIDES
    params = {**G.DEFAULT_PARAMS, **(params or {})}
    P = TaskParams(cloth_yaw_deg=float(yaw), flag=False, **{k: float(params[k]) for k in G.PARAM_NAMES})
    P.cloth_x += float(dx)
    P.cloth_y += float(dy)
    task = FoldTask(P)
    v = task.verts()
    fr = task.cloth_frame(v)
    T = task._targets(v, fr)
    plan = task.plan_fold('fwd')
    K = task.K
    N = len(plan['Q']['l'])
    t = np.arange(N) * DT
    tcp = {s: np.array([K.fk(s, q)[0] for q in plan['Q'][s]]) for s in SIDES}
    g = {s: np.zeros(N) for s in SIDES}
    gi, ri = {}, {}
    for i, evs in plan['events'].items():
        for ev, s in evs:
            (gi if ev == 'grasp' else ri)[s] = i
    for s in SIDES:
        g[s][gi[s]:ri[s]] = 1.0
    # vi tri hat (bead) trong co-sim: trung diem 2 dinh vai (cloth_8, cloth_7) o tay trai va (cloth_0, cloth_1) o tay phai, z = 0.01
    V0 = grid_vertices(P.cloth_x, P.cloth_y, yaw)           # vi tri luoi ban dau (giai tich) - khop voi cloth_cosim.xml sinh ra
    c_l = 0.5 * (V0[8] + V0[7])
    c_r = 0.5 * (V0[0] + V0[1])
    return dict(t=t, ql=plan['Q']['l'], qr=plan['Q']['r'], pl=tcp['l'], pr=tcp['r'], gl=g['l'], gr=g['r'], c_l=c_l, c_r=c_r,
                verts0=v, idx_l=plan['info']['l']['idx'], idx_r=plan['info']['r']['idx'], tgt_l=plan['info']['l']['target_xy'],
                tgt_r=plan['info']['r']['target_xy'], grasp_xy_l=T['l']['xy'], grasp_xy_r=T['r']['xy'],
                theta=plan['theta'], phases=plan['phases'], gi=gi, ri=ri)


def save_mat(d, path):
    from scipy.io import savemat
    row = lambda a: np.asarray(a, float).reshape(1, -1)
    savemat(path, dict(t=row(d['t']), ql=d['ql'], qr=d['qr'], pl=d['pl'], pr=d['pr'], gl=row(d['gl']), gr=row(d['gr']),
                       c_l=row(d['c_l']), c_r=row(d['c_r']), verts0=d['verts0'], idx_l=np.array([[d['idx_l']]], float),
                       idx_r=np.array([[d['idx_r']]], float), tgt_l=row(d['tgt_l']), tgt_r=row(d['tgt_r']),
                       grasp_xy_l=row(d['grasp_xy_l']), grasp_xy_r=row(d['grasp_xy_r'])))


def save_csv(d, path):
    M = np.column_stack([d['t'], d['ql'], d['qr'], d['pl'], d['pr'], d['gl'], d['gr']])
    np.savetxt(path, M, delimiter=',', fmt='%.8f', comments='',
               header='t,ql1..ql6,qr1..qr6,plx,ply,plz,prx,pry,prz,gl,gr (thu tu khop = JOINT_ORDER cua ur_kin)')


def grid_vertices(cx, cy, yaw_deg, n=9, spacing=0.0375, z=0.01):
    """Vi tri ban dau cua luoi vai 9x9 (chi so dinh = ix*9 + iy, ix: doc x truoc xoay, iy: doc y) sau khi xoay yaw quanh tam."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    out = []
    for ix in range(n):
        for iy in range(n):
            lx, ly = (ix - (n - 1) / 2) * spacing, (iy - (n - 1) / 2) * spacing
            out.append([cx + c * lx - s * ly, cy + s * lx + c * ly, z])
    return np.array(out)


def write_cloth_xml(template, out_path, dx, dy, yaw, base_x=0.38):
    """Sua cloth_cosim.xml mau: dat tam vai, xoay (quat - khong phu thuoc don vi goc cua <compiler>), dat 2 hat + anchor 4 rang buoc."""
    x = open(template, encoding='utf-8').read()
    cx, cy = base_x + dx, dy
    V = grid_vertices(cx, cy, yaw)
    bl, br = 0.5 * (V[8] + V[7]), 0.5 * (V[0] + V[1])
    half = np.radians(yaw) / 2
    quat = f'{np.cos(half):.9f} 0 0 {np.sin(half):.9f}'
    x, n1 = re.subn(r'(<flexcomp name="cloth"[^>]*?)pos="[^"]*"( quat="[^"]*")?', lambda m: f'{m.group(1)}pos="{cx:.6f} {cy:.6f} 0.01" quat="{quat}"', x, flags=re.S)  # chiu duoc ca file mau da bi sua truoc do
    x, n2 = re.subn(r'<body name="bead_l" pos="[^"]*"', f'<body name="bead_l" pos="{bl[0]:.6f} {bl[1]:.6f} {bl[2]:.6f}"', x)
    x, n3 = re.subn(r'<body name="bead_r" pos="[^"]*"', f'<body name="bead_r" pos="{br[0]:.6f} {br[1]:.6f} {br[2]:.6f}"', x)
    rep = [('bead_l', 'cloth_8', V[8] - bl), ('bead_l', 'cloth_7', V[7] - bl), ('bead_r', 'cloth_0', V[0] - br), ('bead_r', 'cloth_1', V[1] - br)]
    n4 = 0
    for b, c, a in rep:
        x, k = re.subn(rf'<connect body1="{b}" body2="{c}" anchor="[^"]*"/>',
                       f'<connect body1="{b}" body2="{c}" anchor="{a[0]:.6f} {a[1]:.6f} {a[2]:.6f}"/>', x)
        n4 += k
    if (n1, n2, n3, n4) != (1, 1, 1, 4):
        raise RuntimeError(f'cloth_cosim.xml mau co dinh dang khac du kien (khop {n1},{n2},{n3},{n4}); khong sua duoc tu dong.')
    open(out_path, 'w', encoding='utf-8').write(x)
    return bl, br


def find_template():
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (os.path.join(here, '..', 'cosim', 'cloth_cosim.xml'), os.path.join(here, 'cloth_cosim.xml'), os.path.join(G.PROJECT, '..', 'cosim', 'cloth_cosim.xml')):
        if os.path.exists(c):
            return c
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dx', type=float, default=0.0)
    ap.add_argument('--dy', type=float, default=0.0)
    ap.add_argument('--yaw', type=float, default=0.0)
    ap.add_argument('--model', default='', help='chinh sach RL (.zip); neu co thi RL chon tham so')
    for k, (lo, hi, df) in G.PARAM_SPEC.items():
        ap.add_argument('--' + k.replace('_', '-'), type=float, default=None, help=f'mac dinh {df}')
    ap.add_argument('--base-x', type=float, default=G.BASE_X0, help='x (m) cua tam vai khi dx = 0. Mac dinh 0.34 (khung RL da huan luyen lai); doi gia tri nay se dich dx tuong ung')
    ap.add_argument('--cloth-template', default='', help='duong dan cloth_cosim.xml mau (thu muc cosim)')
    ap.add_argument('--out', default='plans/plan')
    a = ap.parse_args()
    dx_eff = a.dx + (a.base_x - G.BASE_X0)        # dx trong khung RL (tam vai x = BASE_X0 + dx)
    params = dict(G.DEFAULT_PARAMS)
    given = [k for k in G.PARAM_NAMES if getattr(a, k) is not None]
    in_range = all(lo <= val <= hi for val, (lo, hi) in
                   zip((dx_eff, a.dy, a.yaw), (G.POSE_RANGE['dx'], G.POSE_RANGE['dy'], G.POSE_RANGE['yaw'])))
    if a.model:
        if in_range:
            from stable_baselines3 import SAC, PPO
            try:
                pol = SAC.load(a.model)
            except Exception:
                pol = PPO.load(a.model)
            act, _ = pol.predict(G.pose_to_obs(dx_eff, a.dy, a.yaw), deterministic=True)
            params = G.action_to_params(act)
        elif not given:
            params = dict(G.RLMEAN)
            print('CANH BAO: vi tri vai (dx hieu dung %.3f m so voi goc 0.34 m) nam NGOAI khoang RL da hoc -> khong dung RL, dung bo co dinh rlmean.' % dx_eff)
    for k in G.PARAM_NAMES:
        v = getattr(a, k)
        if v is not None:
            params[k] = v
    if a.base_x != G.BASE_X0:
        print(f'Diem goc vai: x = {a.base_x:.3f} m (khung RL: {G.BASE_X0:.2f} m) -> dx hieu dung = {dx_eff:+.3f} m')
    if not in_range:
        print('CANH BAO: vi tri vai nam ngoai khoang POSE_RANGE da kiem tra cho RL; ke hoach co the that bai (dung bo tham so co dinh / xem ban do vung gap).')
    print('Tham so:', {k: round(v, 4) for k, v in params.items()})
    dx_ft = dx_eff + (G.BASE_X0 - G.FT_X0)         # dx so voi x = 0.38 m (khung cua fold_task)
    d = build_plan(dx_ft, a.dy, a.yaw, params)
    os.makedirs(a.out, exist_ok=True)
    save_mat(d, os.path.join(a.out, 'plan_half.mat'))
    save_csv(d, os.path.join(a.out, 'plan_half.csv'))
    tpl = a.cloth_template or find_template()
    if tpl:
        write_cloth_xml(tpl, os.path.join(a.out, 'cloth_cosim.xml'), dx_ft, a.dy, a.yaw)
    else:
        print('Khong tim thay cloth_cosim.xml mau -> bo qua tao XML (dung --cloth-template).')
    json.dump(dict(dx=a.dx, dy=a.dy, yaw=a.yaw, base_x=a.base_x, dx_eff=dx_eff, dx_ft=dx_ft, params=params, n_samples=int(len(d['t'])), T_s=float(d['t'][-1]),
                   c_l=d['c_l'].tolist(), c_r=d['c_r'].tolist(), grasp_idx=d['gi'], release_idx=d['ri']),
              open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
    print(f'Da ghi {a.out}/ : {len(d["t"])} mau, {d["t"][-1]:.2f} s; c_l={np.round(d["c_l"], 4)}, c_r={np.round(d["c_r"], 4)}')


if __name__ == '__main__':
    main()
