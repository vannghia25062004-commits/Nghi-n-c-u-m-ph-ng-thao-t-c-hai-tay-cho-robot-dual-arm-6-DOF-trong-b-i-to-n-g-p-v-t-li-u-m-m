"""LOI CUA PHAN RL: chay MOT lan gap vai (MuJoCo thuan) voi vi tri vai + bo tham so cho truoc, tra ve ket qua do duoc.

Cac file khac (collect_data, fold_gym_env, train_rl, eval_rl, make_plan) deu goi vao day.

Dat thu muc `rl_gapvai/` canh thu muc `dean_yumi/` (hoac dat bien moi truong YUMI_DIR tro toi thu muc co fold_task.py).

Quy uoc:
  - Vi tri vai = (dx, dy, yaw): dich so voi vi tri mac dinh (m) va xoay (do).
  - Bo tham so RL chon = 5 so (xem PARAM_SPEC), phan con lai cua ke hoach (IK, kiem tra an toan) van do fold_task.py lam.
  - Phan thuong dua tren sai so goc gap (mm) - cung chi tieu `evaluate_fold` cua fold_task.py.
"""
import os
import sys
import time
import math
import multiprocessing as mp
import numpy as np


# --------------------------------------------------------------------------- tim thu muc project
def _find_project():
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get('YUMI_DIR', ''), here, os.path.join(here, '..'),
             os.path.join(here, '..', 'dean_yumi'), os.path.join(here, 'dean_yumi')]
    for c in cands:
        if c and os.path.exists(os.path.join(c, 'fold_task.py')) and os.path.exists(os.path.join(c, 'ur_kin.py')):
            return os.path.abspath(c)
    raise RuntimeError('Khong tim thay fold_task.py. Dat rl_gapvai/ canh thu muc dean_yumi/ '
                       'hoac dat bien moi truong YUMI_DIR = duong dan thu muc dean_yumi.')


PROJECT = _find_project()
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

# --------------------------------------------------------------------------- khong gian vi tri vai va tham so
# Khoang dat vai. DO THUC NGHIEM (30 vi tri ngau nhien trong khoang cu dx -3..+1 cm, dy +-2 cm, yaw -4..+2 do, tham so mac dinh): chi 4/30 DAT.
# Vai dat gan robot hon ~1.2 cm (dx < -1.2 cm) thuong that bai ngay o buoc IK 'tu the san sang' (ngoai tam voi) va doi tham so khong cuu duoc;
# lech |dy| > ~1.3 cm thuong that bai o doan thang 'carry/lower' (mot so truong hop cuu duoc bang tilt_far_deg). Vi vay khoang mac dinh duoi day
# duoc thu hep o phia dx am; co the doi cho hop ly (mo rong se co nhieu truong hop that bai 'khong cuu duoc' hon).
POSE_RANGE = {'dx': (-0.03, 0.05), 'dy': (-0.12, 0.12), 'yaw': (-15.0, 10.0)}   # vung thu hep (muc tieu ~90% dat): dx -3..+5 cm, dy +-12 cm, yaw -15..+10 do
POSE_NAMES = ('dx', 'dy', 'yaw')

# Vi tri x (m) cua tam vai khi dx = 0 trong KHUNG DA HUAN LUYEN RL / thu du lieu (fold_task.TaskParams.cloth_x). Dung --base-x cua make_plan.py de dat lai
# diem goc (vi du 0.34 = gan canh tay hon) ma khong lam sai khung cua chinh sach RL: make_plan doi ve dx_hieu_dung = dx + (base_x - BASE_X0).
BASE_X0 = 0.31          # DIEM GOC MOI cua vai (khung RL): tam vai x = BASE_X0 + dx. (Ban cu: 0.38)
FT_X0 = 0.38            # x tam vai mac dinh trong fold_task.TaskParams (khong doi) - dung de doi khung
# Bo tham so co dinh lay tu trung binh chinh sach RL (dung khi vai ngoai khoang RL da hoc)
RLMEAN = {'inset_a': 0.002, 'inset_b': 0.011, 'z_arc_fwd': 0.161, 'tilt_far_deg': 5.2, 'z_carry': 0.155}

# Bo tham so do RL chon: ten -> (can duoi, can tren, mac dinh cua fold_task.py)
PARAM_SPEC = {
    'inset_a':      (0.000, 0.012, 0.004),   # TCP lui vao trong mep gan (m)
    'inset_b':      (0.004, 0.024, 0.012),   # TCP lui vao trong ria (m)
    'z_arc_fwd':    (0.100, 0.200, 0.150),   # do cao dinh cung (m)
    'tilt_far_deg': (0.0, 6.0, 0.0),         # nghieng gripper ve phia truoc o vung xa (do). Thu 6 mau that: tilt > ~6 do thuong that bai o buoc IK
    'z_carry':      (0.150, 0.240, 0.220),   # do cao TCP khi nang/mang (m). Thu nghiem: ha xuong ~0.16-0.19 cuu duoc nhieu vi tri that bai IK o 0.22; 0.26 thi that bai
}
PARAM_NAMES = tuple(PARAM_SPEC)
DEFAULT_PARAMS = {k: v[2] for k, v in PARAM_SPEC.items()}

TOL_MM = 40.0          # nguong dat (trung voi TaskParams.tol_mm)
R_FAIL = -1.5          # phan thuong khi khong lap duoc ke hoach / vai loi
TARGET_SIZE_CM = (15.0, 30.0)


def pose_to_obs(dx, dy, yaw):
    """Chuan hoa (dx, dy, yaw) ve [-1, 1]."""
    v = {'dx': dx, 'dy': dy, 'yaw': yaw}
    return np.array([2 * (v[k] - POSE_RANGE[k][0]) / (POSE_RANGE[k][1] - POSE_RANGE[k][0]) - 1 for k in POSE_NAMES], dtype=np.float32)


def action_to_params(a):
    """Hanh dong RL a in [-1,1]^5 -> bo tham so that."""
    a = np.clip(np.asarray(a, dtype=float), -1, 1)
    return {k: float(PARAM_SPEC[k][0] + (a[i] + 1) / 2 * (PARAM_SPEC[k][1] - PARAM_SPEC[k][0])) for i, k in enumerate(PARAM_NAMES)}


def params_to_action(p):
    return np.array([2 * (p[k] - PARAM_SPEC[k][0]) / (PARAM_SPEC[k][1] - PARAM_SPEC[k][0]) - 1 for k in PARAM_NAMES], dtype=np.float32)


TORSO_X = 0.135        # vung cam (giu nguyen vung dat vai cua phien ban truoc: x >= 0.155 m)
TORSO_MARGIN = 0.02    # do du an toan giua mep vai va than (m); mo phong tat va cham nen phai tu loai
CLOTH_HALF = 0.15


def pose_valid(dx, dy, yaw):
    """Vai (30x30, xoay yaw quanh tam) khong duoc xuyen than robot: goc gan nhat phai o x >= TORSO_X + TORSO_MARGIN."""
    c = np.cos(np.radians(yaw)); s = np.sin(np.radians(yaw))
    x_near = BASE_X0 + dx - CLOTH_HALF * (abs(c) + abs(s))
    return bool(x_near >= TORSO_X + TORSO_MARGIN)


# Vung dat vai de SINH DU LIEU cho mang nhin anh (BiFoldNet): vung muc tieu cua nguoi dung (dx +-5 cm, dy +-10 cm, yaw +-10 do) cong bien du ~1-2 cm / 2 do
# de mang khong bi yeu o sat bien. Vung nay KHONG dung cho RL (RL van dung POSE_RANGE).
BIFOLD_RANGE = {'dx': (-0.065, 0.065), 'dy': (-0.115, 0.115), 'yaw': (-12.0, 12.0)}
# Vung muc tieu (de danh gia vong kin va gioi han giao dien)
TARGET_RANGE = {'dx': (-0.05, 0.05), 'dy': (-0.10, 0.10), 'yaw': (-10.0, 10.0)}


def sample_pose_in(rng, R):
    while True:
        p = {k: float(rng.uniform(*R[k])) for k in POSE_NAMES}
        if pose_valid(**p):
            return p


def sample_pose(rng):
    while True:
        p = {k: float(rng.uniform(*POSE_RANGE[k])) for k in POSE_NAMES}
        if pose_valid(**p):
            return p


# --------------------------------------------------------------------------- phan thuong
def reward_from(res, w_tau=0.0, tau_ref=5.0):
    """Phan thuong cua mot lan gap.
       r = 1 - (sai so goc lon nhat)/40 mm, cat o [-1.5, 1]  -> r > 0 tuong ung 'DAT'.
       Khong lap duoc ke hoach / vai loi: R_FAIL.
       w_tau > 0: tru them w_tau * (mo-men RMS cac khop)/tau_ref  (noi voi phan log mo-men; mac dinh tat)."""
    if not res.get('ok_plan', False):
        return R_FAIL
    e = res.get('err_max_mm', float('nan'))
    if not np.isfinite(e):
        return R_FAIL
    r = 1.0 - min(e / TOL_MM, 2.5)
    if w_tau > 0 and np.isfinite(res.get('tau_rms', float('nan'))):
        r -= w_tau * res['tau_rms'] / tau_ref
    return float(max(r, R_FAIL))


# --------------------------------------------------------------------------- mot lan gap (chay trong tien trinh hien tai)
def _blank(dx, dy, yaw, params, reason=''):
    res = dict(dx=float(dx), dy=float(dy), yaw=float(yaw), **{k: float(params[k]) for k in PARAM_NAMES})
    res.update(ok_plan=False, success=False, err_l_mm=float('nan'), err_r_mm=float('nan'), err_max_mm=float('nan'),
               size_u_cm=float('nan'), size_n_cm=float('nan'), tau_rms=float('nan'), tau_peak=float('nan'),
               plan_time_s=float('nan'), min_arm_clear_mm=float('nan'), wall_s=0.0, reason=reason)
    return res


def run_fold(dx, dy, yaw, params=None):
    """Lap ke hoach + chay MuJoCo + danh gia, trong tien trinh hien tai (mat ~1-2 phut). Khong nem loi: loi duoc ghi vao res['reason']."""
    from fold_task import FoldTask, TaskParams, PlanError
    from ur_kin import SIDES
    params = {**DEFAULT_PARAMS, **(params or {})}
    res = _blank(dx, dy, yaw, params)
    t0 = time.time()
    try:
        P = TaskParams(cloth_yaw_deg=float(yaw), flag=False, **{k: float(params[k]) for k in PARAM_NAMES})
        P.cloth_x += float(dx) + (BASE_X0 - FT_X0)    # dx tinh tu BASE_X0
        P.cloth_y += float(dy)
        task = FoldTask(P)                      # co the nem PlanError (IK that bai o tu the san sang)
        plan = task.plan_fold('fwd')            # co the nem PlanError (ngoai tam voi / vi pham an toan)
        res['ok_plan'] = True
        tau = []

        def cb(t, i):                           # mo-men servo cac khop tay (bu trong luc da bat trong fold_task => chi la phan dong)
            tau.append(np.concatenate([np.abs(t.d.actuator_force[t.act[s]]) for s in SIDES]))

        t_start = task.t_global
        task.run_plan(plan, callbacks=[cb])
        m = task.evaluate_fold(plan, t_start)
        vv = task.verts()
        if np.isnan(vv).any():
            res['reason'] = 'vai bi NaN'
            res['ok_plan'] = False
        else:
            res['err_l_mm'], res['err_r_mm'] = m['err_l_mm'], m['err_r_mm']
            res['err_max_mm'] = max(m['err_l_mm'], m['err_r_mm'])
            res['success'] = bool(m['success'])
            a, b = task.cloth_size()
            res['size_u_cm'], res['size_n_cm'] = 100 * a, 100 * b
            res['plan_time_s'] = m['plan_time_s']
            res['min_arm_clear_mm'] = m['min_arm_clear_mm']
            if tau:
                T = np.array(tau)
                res['tau_rms'] = float(np.sqrt(np.mean(T ** 2)))
                res['tau_peak'] = float(T.max())
    except PlanError as e:
        res['reason'] = f'PlanError: {str(e)[:160]}'
    except Exception as e:                      # noqa
        res['reason'] = f'{type(e).__name__}: {str(e)[:160]}'
    res['wall_s'] = time.time() - t0
    return res


# --------------------------------------------------------------------------- mot lan gap trong tien trinh con (chong crash/treo cua MuJoCo)
def _worker(conn, dx, dy, yaw, params):
    try:
        conn.send(run_fold(dx, dy, yaw, params))
    except BaseException as e:                  # noqa
        conn.send(_blank(dx, dy, yaw, {**DEFAULT_PARAMS, **(params or {})}, f'worker: {type(e).__name__}: {e}'))
    finally:
        conn.close()


def run_fold_safe(dx, dy, yaw, params=None, timeout=1200):
    """Nhu run_fold nhung chay trong tien trinh rieng: MuJoCo crash/treo chi lam that bai 1 lan thu, khong lam chet ca qua trinh huan luyen."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    try:
        os.getcwd()
    except FileNotFoundError:                 # thu muc dang dung bi xoa/tao lai (vd. dong bo thu muc) -> spawn se loi neu khong doi
        os.chdir(PROJECT)
    ctx = mp.get_context('spawn')
    rx, tx = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_worker, args=(tx, dx, dy, yaw, params))
    p.start()
    tx.close()
    t0 = time.time()
    res = None
    try:
        if rx.poll(timeout):
            res = rx.recv()
        else:
            res = _blank(dx, dy, yaw, params, f'timeout > {timeout}s')
    except EOFError:
        res = _blank(dx, dy, yaw, params, f'tien trinh con chet (crash MuJoCo?) exitcode={p.exitcode}')
    finally:
        if p.is_alive():
            p.terminate()
        p.join(5)
    res['wall_s'] = res.get('wall_s') or (time.time() - t0)
    return res
