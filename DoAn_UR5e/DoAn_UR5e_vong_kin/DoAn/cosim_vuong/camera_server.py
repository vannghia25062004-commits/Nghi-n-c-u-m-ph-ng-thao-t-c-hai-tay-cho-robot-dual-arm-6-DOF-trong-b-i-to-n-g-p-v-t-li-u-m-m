"""MAY CHU CAMERA + BiFold + PLANNER cho co-sim Simulink (che do 'camera trong vong lap').
Simulink gui vi tri 81 dinh vai DANG MO PHONG (cam bien MuJoCo) -> may chu 'chup' bang camera tren ban (dung camera luc huan luyen),
mang BiFold doan diem kep/tha -> planner + IK -> tra ve goc khop 12 khop (2 tay UR5e x 6 khop), co kep, co hat kep cho Simulink.
Giao tiep qua thu muc live\\ (khong can toolbox): req.csv + req.ok (MATLAB ghi)  ->  resp.mat + cam_live.png (may chu ghi, roi tao resp.ok)
Chay:  python camera_server.py            (de mo san, giu cua so mo; giao_dien_vuong.m tu khoi dong neu chua chay)"""
import os, sys, time, json, traceback, numpy as np, mujoco, scipy.io as sio, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
for p in ('bifold', 'rl_gapvai', 'dean_yumi'): sys.path.insert(0, os.path.join(ROOT, p))
from bifold_common import G, Cam, HALF, pose_from_picks, labels_world
from bifold_load import load_model
from bifold_common import PHRASE
TEXT0 = PHRASE['down'][0]      # cau lenh mac dinh = huong gap ma cac hat kep trong XML da gan san (xem plan_from)
from fold_task import FoldTask, TaskParams, DT, SIDES
import export_vuong as E
import cv2
from bifold_common import IMG_W, IMG_H

LOG_DOAN = True      # True: moi lan BiFold doan ghi 1 dong vao live/lan_doan.csv (GUI doc de lap nhat ky thu nghiem); make_scene tat
INFO = dict(kind='', file='', text='', ms=0.0, heat=None, sig=False)      # thong tin mang dang dung (cho banner/heatmap tren video)
NAMES = ['Gap TRAI', 'Gap PHAI', 'Tha TRAI', 'Tha PHAI']
COLS = [(0, 255, 0), (255, 255, 0), (0, 128, 255), (255, 0, 255)]            # BGR, giong thu tu 4 diem

def _heat_inset(w=200, h=150):
    H = INFO['heat']
    if H is None: return None
    import torch.nn.functional as Fn
    p = Fn.softmax(torch.as_tensor(H).flatten(1), -1).view(H.shape).numpy(); out = np.zeros((H.shape[1], H.shape[2], 3), np.float32)
    for j in range(4):
        m = p[j] / (p[j].max() + 1e-12); out += m[..., None] * np.array(COLS[j], np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8); out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    return out

def overlay_full(full, uv, path):
    """Ve len anh camera 640x480: 4 diem BiFold (co nhan), heatmap BiFold (goc duoi trai) va BANNER tren cung ghi ro mang dang dung + cau lenh."""
    im = cv2.cvtColor(full, cv2.COLOR_RGB2BGR); F = cv2.FONT_HERSHEY_SIMPLEX
    if uv is not None:
        k = full.shape[1] / IMG_W
        for j, (u_, v_) in enumerate(uv):
            c = (int(round(u_ * k)), int(round(v_ * k))); cv2.circle(im, c, 12, COLS[j], 3, cv2.LINE_AA)
            cv2.putText(im, NAMES[j], (c[0] + 16, c[1] + 5), F, 0.5, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(im, NAMES[j], (c[0] + 16, c[1] + 5), F, 0.5, COLS[j], 1, cv2.LINE_AA)
        hm = _heat_inset()
        if hm is not None:
            h, w = hm.shape[:2]; y0 = im.shape[0] - h - 6; x0 = 6
            im[y0:y0 + h, x0:x0 + w] = (0.25 * im[y0:y0 + h, x0:x0 + w] + 0.75 * hm).astype(np.uint8)
            cv2.rectangle(im, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 1); cv2.putText(im, 'heatmap BiFold (4 diem)', (x0 + 4, y0 + 14), F, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    ban = np.zeros((84, im.shape[1], 3), np.uint8); sig = INFO['sig']
    ban[:] = (40, 120, 40) if sig else (20, 90, 200)
    cv2.putText(ban, ('BiFold GOC: SigLIP + LoRA + Transformer (%s)' % INFO['file']) if sig else ('Mang U-Net nho (%s) - KHONG phai BiFold goc' % INFO['file']), (8, 24), F, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(ban, ('Cau lenh: "%s"' % INFO['text'][:70]) if sig else 'Khong co cau lenh', (8, 50), F, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(ban, 'Doc anh -> 4 diem kep/tha (xem nhan) | suy luan %.0f ms' % INFO['ms'], (8, 74), F, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    im = np.vstack([ban, im])
    if path: cv2.imwrite(path, im)
    return im

LIVE = os.path.join(HERE, 'live')
T_BLEND = 3.0      # s: chuyen tu tu the cho ve tu the san sang cua planner (noi suy khop, co kiem tra an toan)
PAD = 50           # mau giu yen o cuoi
NJ = 6                                  # so khop moi tay (UR5e); thu tu 12 khop Simulink = [tay trai 1..6, tay phai 1..6]

def nominal_params(dx=0.03, dy=0.0, yaw=-4.0):
    P = TaskParams(cloth_yaw_deg=yaw, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); P.cloth_x += dx + (G.BASE_X0 - G.FT_X0); P.cloth_y += dy
    # M6, Tables 1 and 2: https://doi.org/10.3390/su17041388
    # Match the mean of the measured warp/weft bending rigidities with the
    # existing isotropic Flex model. 1 cN cm = 1e-4 N m.
    P.areal_mass = 0.25336
    P.thickness = 0.00062
    bending = 0.5 * (0.0743 + 0.0370) * 1e-4
    P.bend_len = (bending / (P.areal_mass * 9.81)) ** (1 / 3)
    P.qd_max_deg = float(os.environ.get('YUMI_QD', 150.0))              # gioi han toc do khop (do/s): UR5e: 180 do/s moi khop (thong so hang); truoc day 90 (gia thiet)
    P.speed_scale = float(os.environ.get('YUMI_SPEED', 2.0))      # >1: tay di nhanh hon -> mo phong ngan hon (mac dinh 2x; dat bien moi truong YUMI_SPEED=1 de ve toc do cu)
    return P

def set_verts(task, V):
    m, d = task.m, task.d
    for i, b in enumerate(task.vbody):
        adr = m.jnt_qposadr[m.body_jntadr[b]]; d.qpos[adr:adr + 3] = V[i] - m.body_pos[b]
        dv = m.jnt_dofadr[m.body_jntadr[b]]; d.qvel[dv:dv + 3] = 0
    mujoco.mj_forward(m, d)

def to12(ql, qr):
    """(N,6) goc khop tay trai, (N,6) tay phai (rad) -> (N,12) do, thu tu [trai 1..6, phai 1..6] (cung thu tu q_meas / Gain0..11 trong Simulink)."""
    return np.degrees(np.c_[np.asarray(ql, float), np.asarray(qr, float)])

def from12(task, q12):
    """q12 = goc do tu Simscape (q_meas) theo thu tu [tay trai 6 khop; tay phai 6 khop], don vi do."""
    q = np.radians(np.asarray(q12, float))
    for s, qq in (('l', q[:NJ]), ('r', q[NJ:2 * NJ])): task.d.qpos[task.K.qadr[s]] = qq

def qmeas_from(ql, qr):
    return np.degrees(np.r_[np.asarray(ql, float), np.asarray(qr, float)])

TILTS = (8.0,); ROT_OK = 70.0; TILT_FAR = None                                                                                # goc nghieng gripper (do) o doan mang/tha (0 = thang dung)

from bifold_common import nominal_home as B_nominal_home

def nominal_home():
    return B_nominal_home(nominal_params())      # dinh nghia chung voi gen_data.py (bifold_common.nominal_home) de anh huan luyen khop anh luc chay

SWAP_MODE = os.environ.get('SWAP_MODE', '0')   # 0: khong doi; 1: doi khi gap ve -y; 2: doi khi gap ve +y; 3: doi ca hai
SWAP_NEG_Y = SWAP_MODE != '0'      # True: gap doc theo y ve phia -y (huong 4) -> doi tay nao nam mep gan/xa (kiem tra: tranh va cham hai tay UR5e)


def edge_row_idx(V, xy, u, k=3):
    """k dinh vai sat MEP (hang dinh o canh nguoc huong gap) gan diem kep xy nhat. Chon hang theo hinh hoc vai that: khong phu thuoc sai so uoc luong theo huong gap."""
    d = V[:, :2] - xy; dist = np.linalg.norm(d, axis=1); uc = V[:, :2] @ u
    sp = float(np.min(np.linalg.norm(V[1:9, :2] - V[:8, :2], axis=1)))
    return [int(j) for j in np.argsort(np.where((uc - uc.min()) < 0.5 * sp, dist, 1e9))[:k]]

PLACE_DEVIATION_LIMIT_M = 0.030


def place_deviation(uv, A):
    """Do lech lon nhat cua hai diem tha so voi hinh hoc gap doi, tinh theo met."""
    if not np.all(np.isfinite(uv)):
        return float("nan")
    xy = np.c_[uv, np.ones(4)] @ A
    cx, cy, yaw = pose_from_picks(xy[0], xy[1])
    labels = labels_world(cx, cy, yaw)
    expected = np.array([labels["place_l"], labels["place_r"]])
    return float(np.linalg.norm(xy[2:] - expected, axis=1).max())


class KiemTraLoi(RuntimeError):
    """Loi do kiem tra an toan: he thong DUNG lai, khong gap (thong bao hien tren giao dien)."""

def check_place_deviation(dev):
    if not np.isfinite(dev) or dev >= PLACE_DEVIATION_LIMIT_M:
        raise KiemTraLoi('Diem tha BiFold lech %.2f mm so voi hinh hoc gap doi. De gap, do lech phai duoi %.0f mm.' % (1000 * dev, 1000 * PLACE_DEVIATION_LIMIT_M))


def _warn(msg):
    """Canh bao khong nghiem trong (van chay): in ra + ghi vao live/warn.txt de giao dien hien."""
    print('[CANH BAO] ' + msg, flush=True)
    try:
        os.makedirs(LIVE, exist_ok=True)
        with open(os.path.join(LIVE, 'warn.txt'), 'a', encoding='utf-8') as f: f.write(msg + '\n')
    except Exception: pass

RANGE_MARGIN = dict(dx=0.01, dy=0.01, yaw=2.0)      # sai so cho phep cua uoc luong tu anh so voi vung chuan (dx 0.05, dy 0.10, yaw 10 do)

def check_vision(V, uv, est, dev, A):
    """Kiem tra ket qua nhin truoc khi lap ke hoach. Sai -> KiemTraLoi (dung chay)."""
    xy = np.c_[uv, np.ones(4)] @ A; cx, cy, yaw = est
    if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(est)): raise KiemTraLoi('BiFold tra ve diem khong hop le (NaN).')
    if np.any(uv[:, 0] < 0) or np.any(uv[:, 0] > IMG_W) or np.any(uv[:, 1] < 0) or np.any(uv[:, 1] > IMG_H): raise KiemTraLoi('BiFold chon diem nam ngoai anh camera: %s' % np.round(uv, 1).tolist())
    dpick = float(np.linalg.norm(xy[0] - xy[1]))
    if not (0.15 < dpick < 0.35): raise KiemTraLoi('Hai diem kep BiFold chon cach nhau %.0f mm (vai rong ~%.0f mm): nhin sai.' % (1000 * dpick, 2000 * HALF))
    check_place_deviation(dev)
    # doi chieu voi vi tri vai do duoc tu 81 dinh (Simulink)
    c = V[:, :2].mean(0); e = float(np.linalg.norm(c - np.array([cx, cy])))
    if e > 0.03: raise KiemTraLoi('Tam vai BiFold uoc luong lech %.0f mm so voi tam 81 dinh vai (> 30 mm): nhin sai.' % (1000 * e))
    d = V[8, :2] - V[0, :2]; ang = np.degrees(np.arctan2(d[1], d[0])); dy_ = ((yaw - ang + 45.0) % 90.0) - 45.0
    if abs(dy_) > 5.0: raise KiemTraLoi('Goc xoay vai BiFold uoc luong lech %.1f do so voi 81 dinh vai (> 5 do): nhin sai.' % dy_)
    return dict(centre_mm=1000 * e, yaw_deg=dy_)

def check_plan(plan):
    """Kiem tra ke hoach: dich gap bi rut ngan nhieu -> canh bao / dung."""
    worst = 0.0
    for s, inf in plan['info'].items():
        worst = max(worst, float(np.linalg.norm(np.asarray(inf['plan_xy']) - np.asarray(inf['target_xy']))))
    if worst > 0.030: raise KiemTraLoi('Ke hoach phai rut ngan quang gap %.0f mm (> 30 mm): tu the nay tay khong voi du, gap khong dat.' % (1000 * worst))
    if worst > 0.005: _warn('Ke hoach rut ngan quang gap %.0f mm so voi gap ly tuong (sai so cuoi co the lon hon binh thuong).' % (1000 * worst))
    return worst


class Perception:
    def __init__(self, model, text=TEXT0):
        self.pred = load_model(model); self.A = self.pred.A; self.text = text; INFO.update(sig=bool(self.pred.sig), file=os.path.basename(str(model)), text=text)
        self.rt = FoldTask(nominal_params()); self.cam = Cam(self.rt); self.q_home = nominal_home()
    def perceive(self, V, q12=None, run_net=True, out_png=None):
        """Camera 'chup' canh dung tu 81 dinh vai (+ goc 12 khop that neu co); neu run_net: BiFold doan 4 diem -> uoc luong khung vai."""
        if run_net == 'skip':                                   # khung cho vai yen: khong ve anh, khong chay mang (chi cap nhat hinh hien thi moi 10 khung)
            self.skipc = getattr(self, 'skipc', 0) + 1
            if self.skipc % 10: return None, None, None
        set_verts(self.rt, V)
        if q12 is not None: from12(self.rt, q12)
        try: rgb_ = [float(x) for x in open(os.path.join(LIVE, 'color.txt'), encoding='utf-8').read().split()[:3]]      # mau vai do giao dien ghi (doi duoc khong can khoi dong lai may chu)
        except (OSError, ValueError): rgb_ = [0.85, 0.2, 0.2]                                                      # khong co file -> mau do mac dinh
        if len(rgb_) == 3: self.rt.m.flex_rgba[0, :3] = rgb_
        mujoco.mj_forward(self.rt.m, self.rt.d)
        rend = self.cam.rend; rend.update_scene(self.rt.d, camera=self.cam.cam); full = rend.render().copy()          # anh day du 640x480 de HIEN THI
        img = cv2.resize(full, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA); uv = est = None                      # 160x120 cho BiFold (giong het luc huan luyen)
        if run_net is True:
            try: self.text = open(os.path.join(LIVE, 'text.txt'), encoding='utf-8').read().strip() or self.text      # cau lenh do giao dien ghi (doi duoc khong can khoi dong lai may chu)
            except OSError: pass
            print('>>> BiFold NHAN cau lenh:', repr(self.text), '| mau vai RGB:', np.round(self.rt.m.flex_rgba[0, :3], 2).tolist(), flush=True)      # kiem tra cau + mau dang dung
            t_ = time.time(); uv = self.pred.predict(img, self.text); INFO.update(ms=1000 * (time.time() - t_), text=self.text, heat=getattr(self.pred, 'last', None))
            dev = place_deviation(uv, self.A); INFO.update(fixed=False, dev_mm=1000 * dev)
            self._pending_dev = dev
            self._nn = getattr(self, '_nn', 0) + 1; print('    [lan doan #%d] do lech diem tha = %.2f mm (chi gap khi duoi %.0f mm) | 2 diem kep (px): %s' % (self._nn, 1000 * dev, 1000 * PLACE_DEVIATION_LIMIT_M, np.round(uv[:2], 0).tolist()), flush=True)      # tung lan BiFold doan
            if LOG_DOAN:
                try:
                    _f = os.path.join(LIVE, 'lan_doan.csv'); _new = not os.path.exists(_f)
                    with open(_f, 'a', encoding='utf-8') as _fh:
                        if _new: _fh.write('n,dev_mm,sua,ms\n')
                        _fh.write('%d,%.3f,%d,%.0f\n' % (self._nn, 1000 * dev, 0, INFO.get('ms', 0.0)))
                except Exception: pass
            check_place_deviation(dev)
            try:      # luu anh BiFold voi cac diem mang du doan de so voi anh luc huan luyen
                _im = cv2.cvtColor(cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
                for _j in range(4): cv2.circle(_im, (int(uv[_j, 0] * 4), int(uv[_j, 1] * 4)), 10, [(0, 255, 0), (255, 255, 0), (0, 128, 255), (255, 0, 255)][_j], 2)
                cv2.imwrite(os.path.join(LIVE, 'net_in_%d.png' % self._nn), _im)
            except Exception: pass
            xy = np.c_[uv, np.ones(4)] @ self.A; est = pose_from_picks(xy[0], xy[1], xy[2], xy[3])
        if uv is not None: self.last_uv = uv; self.last_est = est
        self.view = overlay_full(full, uv if (uv is not None or run_net != 'skip') else getattr(self, 'last_uv', None), out_png)
        return img, uv, est
    def process(self, V, out_png=None):
        img, uv, est = self.perceive(V, None, True, out_png); return self.plan_from(V, est, uv)
    def plan_from(self, V, est, uv):
        """Thu lan luot cac goc nghieng gripper (0 = thang dung, uu tien) o doan mang/tha; nhan phuong an dau tien ma co tay xoay <= ROT_OK do, khong thi lay phuong an xoay it nhat."""
        best = None; tl = (TILT_FAR,) if TILT_FAR is not None else TILTS
        for tilt in tl:
            getattr(self, 'check_run', lambda: None)()
            try: r = self._plan_from(V, est, uv, tilt)
            except GuiRunStopped:
                raise
            except Exception as e:
                if best is None: err = e
                continue
            pl = r['plan']; g = min(pl['events']); q = r['Qr']; nb = r['n'] - len(pl['Q']['l']) - 50
            rot = float(np.degrees(max(np.abs(q[0][nb + g] - self.q_home['l']).max(), np.abs(q[1][nb + g] - self.q_home['r']).max())))
            print('  [Ke hoach] nghieng gripper %.0f do -> co tay xoay toi da %.0f do' % (tilt, rot), flush=True)
            if best is None or rot < best[0]: best = (rot, r)
            if rot <= ROT_OK: break
        if best is None: raise err
        check_plan(best[1]['plan'])
        return best[1]

    def frame_from(self, est):
        """Khung vai (u = huong gap, n = ngang) tu tu the uoc luong; gap tu mep xa vao mep gan: giu tay trai o phia tay trai (khong bat cheo), chi doi huong gap."""
        cx, cy, yaw = est
        th = np.radians(yaw); u = np.array([np.cos(th), np.sin(th)]); n = np.array([-np.sin(th), np.cos(th)]); c = np.array([cx, cy])
        if n[1] < -0.7: n = -n
        if abs(n[1]) < 0.7 and ((SWAP_MODE in ('1', '3') and u[1] < 0) or (SWAP_MODE in ('2', '3') and u[1] > 0)): n = -n        # gap doc theo y ve phia -y (huong 4): doi tay nao nam mep gan/xa
        fr = dict(theta=th, u=u, n=n, a0=c @ u - HALF, a1=c @ u + HALF, b0=c @ n - HALF, b1=c @ n + HALF); fr.update(b0_all=fr['b0'], b1_all=fr['b1'], a0_all=fr['a0'], a1_all=fr['a1'])
        return fr

    def bead_groups(self, V, est):
        """Cac dinh vai ma planner se kep (moi tay grip_k dinh sat mep) va dich ly tuong, cho tu the vai uoc luong -> make_scene gan hat kep dung cho do (khong can dinh co dinh)."""
        cx, cy, yaw = est
        P = nominal_params(); P.tilt_far_deg = TILTS[0]; P.cloth_yaw_deg = yaw; P.cloth_x = cx; P.cloth_y = cy
        task = FoldTask(P); set_verts(task, V); fr = self.frame_from(est); T = task._targets(V, fr); idx = {}
        for s in ('l', 'r'):
            idx[s] = edge_row_idx(V, T[s]['xy'], fr['u'], task.p.grip_k_fwd)
        return idx, T

    def _plan_from(self, V, est, uv, tilt):
        cx, cy, yaw = est
        P = nominal_params(); P.tilt_far_deg = tilt; P.cloth_yaw_deg = yaw; P.cloth_x = cx; P.cloth_y = cy                  # tu the vai DO MANG uoc luong -> tu the san sang cua tay
        FoldTask.PREFER = self.q_home                                                                 # tu the san sang gan tu the cho cua tay (tranh lat co tay / vung tay manh luc chuyen)
        try: task = FoldTask(P)
        finally: FoldTask.PREFER = None
        check_run = getattr(self, 'check_run', None)
        if check_run is not None:
            solve_ik = task.K.ik

            def checked_ik(*args, **kwargs):
                check_run()
                return solve_ik(*args, **kwargs)

            task.K.ik = checked_ik
        q_ready = {k: task.q_cur[k].copy() for k in ('l', 'r')}
        task.q_home = {k: self.q_home[k].copy() for k in ('l', 'r')}                                  # hat giong IK cho planner = tu the cho that (de chon nhanh IK gan tu the cho)
        task.q_cur = {k: self.q_home[k].copy() for k in ('l', 'r')}                                   # ke hoach XUAT PHAT TU THE CHO that (khong qua tu the san sang trung gian): approach di thang tu cho -> tren diem gap
        set_verts(task, V)                                                                            # nhung dinh vai la dinh DANG QUAN SAT (tu Simulink)
        fr = self.frame_from(est)
        task.cloth_frame = lambda v=None, fr=fr: fr
        FoldTask.PREFER = self.q_home
        kdir = int(round(yaw / 90.0)) % 4                                                              # huong gap (0..3) tu tu the uoc luong
        order = (3, 1, 2) if kdir == 1 else (1, 2, 3)                                                 # huong 3 (k=1): cach 1, 2 luon that bai (~35 s) -> di thang cach 3 truoc
        plan = None; last_err = None
        try:
            for mode in order:
                getattr(self, 'check_run', lambda: None)()
                t_a = time.time()
                task.q_cur = {kk: (self.q_home[kk] if mode == 1 else q_ready[kk]).copy() for kk in ('l', 'r')}
                task.q_home = {kk: (self.q_home[kk] if mode != 3 else q_ready[kk]).copy() for kk in ('l', 'r')}
                FoldTask.PREFER = self.q_home if mode != 3 else None
                try: plan = task.plan_fold('fwd'); print('  [Ke hoach] cach %d OK %.0f s' % (mode, time.time() - t_a), flush=True); break
                except GuiRunStopped: raise
                except Exception as e_: last_err = e_; print('  [Ke hoach] cach %d that bai sau %.0f s' % (mode, time.time() - t_a), flush=True)
            if plan is None: raise last_err
        finally: FoldTask.PREFER = None
        idx = {}
        for i_, evs_ in plan['events'].items():
            for ev_, s_ in evs_:
                if ev_ == 'grasp': idx[s_] = edge_row_idx(V, task.K.fk(s_, plan['Q'][s_][i_])[0][:2], fr['u'], task.p.grip_k_fwd)
        bd = _read_beads()
        if not all(len(set(idx[s]) & set(bd[s])) >= 2 for s in ('l', 'r')): raise RuntimeError(f'dinh bi kep {idx} khac cac hat kep gan trong canh (make_scene): hay chay lai Dat vai o vi tri moi voi DUNG cau lenh')
        Ql, Qr = plan['Q']['l'], plan['Q']['r']; dmax = max(np.abs(Ql[0] - self.q_home['l']).max(), np.abs(Qr[0] - self.q_home['r']).max()); nb = max(2, int(1.26 * dmax / DT))   # van toc dinh noi suy cosin <= 1.25 rad/s (gioi han 1.57)
        s_ = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nb, endpoint=False))[:, None]
        Bl = self.q_home['l'] + s_ * (Ql[0] - self.q_home['l']); Br = self.q_home['r'] + s_ * (Qr[0] - self.q_home['r'])
        chk = task.safe.check_plan({'l': Bl, 'r': Br}, DT)
        if not (chk['limit_ok'] and chk['vel_ok'] and chk['collision_free']): raise RuntimeError(f'doan chuyen tu tu the cho -> san sang khong an toan: {chk}')
        _, g = E.plan_arrays(task, plan)
        Qlf = np.vstack([Bl, Ql, np.repeat(Ql[-1:], PAD, 0)]); Qrf = np.vstack([Br, Qr, np.repeat(Qr[-1:], PAD, 0)])
        gl = np.r_[np.zeros(nb), g['l'], np.zeros(PAD)]; gr = np.r_[np.zeros(nb), g['r'], np.zeros(PAD)]
        sm = lambda x: np.convolve(x, np.ones(15) / 15, 'same')
        grip = np.c_[0.025 * (1 - np.clip(sm(gl), 0, 1)), 0.025 * (1 - np.clip(sm(gr), 0, 1))]
        flags = np.c_[gl, gr, np.zeros_like(gl), np.zeros_like(gl)]
        try:                                                                                               # dich THAT cua ke hoach (co the bi rut ngan do tam voi) -> MATLAB cham diem theo dich nay
            inf = plan['info']; os.makedirs(LIVE, exist_ok=True)
            _wr(os.path.join(LIVE, 'targets.txt'), ' '.join('%.6f' % x for x in (list(inf['l']['plan_xy'][:2]) + list(inf['r']['plan_xy'][:2]) + [inf['l']['idx'], inf['r']['idx']])))
        except Exception as e_: print('  (khong ghi duoc targets.txt: %s)' % e_, flush=True)
        return dict(Q=to12(Qlf, Qrf), Qr=(Qlf, Qrf), G=flags, GR=grip, n=len(gl), est=[cx, cy, yaw], uv=uv, plan=plan, task=task, idx=idx)

def _read_beads():
    """Cac dinh co hat kep trong canh (make_scene ghi live/beads.json); khong co file -> cac dinh co dinh cu (8,7,6 / 0,1,2)."""
    try:
        import json; b = json.load(open(os.path.join(LIVE, 'beads.json'), encoding='utf-8')); return {'l': b['l'], 'r': b['r']}
    except Exception: return {'l': [8, 7, 6], 'r': [0, 1, 2]}

VONG_KIN = os.environ.get('VONG_KIN', '1') != '0'          # 1 (mac dinh): vong kin thi giac khi tay dang gap (vong_kin.py); 0: vong ho nhu truoc
from vong_kin import Corrector
STABLE_N, T_MIN, TOL_V, TOL_UV = 6, 1.0, 0.0020, 1.0      # on dinh: 6 khung lien tiep, sau 1 s, dinh vai lech < 1 mm, diem BiFold lech < 1 pixel
MAX_FOLDS_SERVER = 1                                       # so lan gap may chu ho tro (nang cap: them mang/planner cho lan 2)

def tmark(label, tsim=float('nan')):
    """Ghi moc thoi gian vao live/timing.csv (giao dien se in 'he thong lam gi luc nao'). Dinh dang: posix,t_mo_phong,nhan"""
    try:
        os.makedirs(LIVE, exist_ok=True)
        with open(os.path.join(LIVE, 'timing.csv'), 'a', encoding='utf-8') as f: f.write('%.3f,%.2f,%s\n' % (time.time(), tsim, label.replace(',', ';')))
    except Exception: pass


class Server:
    """Xu ly tung khung hinh camera (luong anh), quyet dinh LUC NAO bat dau gap. Cho vai dung yen CHI bang vi tri 81 dinh (re); mang BiFold (nang) chi chay khi vai da yen (va vai khung dau/thua de hinh hien thi con song)."""
    def __init__(self, pc): self.pc = pc; self.gh = []; self.uvp = None; self.nskip = 0; self.pending = False; self.first = False; self.win = -1; self.wn = 0; self.ws = 0.0; self.dvmax = 0.0; self.notify = None; self.last_r = None; self.cl = None
    def handle(self, row, out_png):
        t, st, k = float(row[0]), int(row[1]), int(row[2]); V = row[3:246].reshape(81, 3); q = row[246:258]
        if st != 0 or t < 0.3: self.gh = []; self.pending = False
        if t < 0.05:
            try: os.remove(os.path.join(LIVE, 'warn.txt'))
            except OSError: pass
        if t < 0.05: self.first = False; self.win = -1; self.wn = 0; self.ws = 0.0; self.uvp = None; self.nskip = 0; self.dvmax = 0.0
        if not self.first: tmark('May chu: nhan khung hinh dau tien tu Simulink', t); self.first = True
        if st == 0:
            self.gh = (self.gh + [V])[-STABLE_N:]
            dv = max(np.abs(h - V).max() for h in self.gh) if len(self.gh) >= STABLE_N else float('nan'); self.dvmax = max(self.dvmax, dv) if dv == dv else self.dvmax
            geo_ok = len(self.gh) >= STABLE_N and t >= T_MIN and bool(dv <= TOL_V)
            self.nskip += 1
            run = 'skip' if self.pending else (True if (geo_ok or self.nskip >= 100) else (False if self.uvp is None else 'skip'))        # mang CHI chay khi vai da yen (hoac moi 100 khung de hinh hien thi); khung dau chi ve anh, khong chay mang
            if run is True: self.nskip = 0
        else: dv = 0.0; geo_ok = False; run = False
        t_h = time.time()
        img, uv, est = self.pc.perceive(V, q, run_net=run, out_png=out_png)
        self.wn += 1; self.ws += time.time() - t_h
        du = 0.0
        if uv is not None:
            du = float(np.abs(uv - self.uvp).max()) if self.uvp is not None else float('inf')      # lan doan dau tien: chua co lan truoc de doi chieu -> cho them 1 lan doan on dinh nua
            self.uvp = uv
        w_ = int(t // 2)
        if w_ != self.win and t >= 0.05:                       # moi 2 s mo phong: 1 moc (de tinh Simulink chay cham may lan so voi thoi gian thuc)
            tmark('Mo phong t=%d s (%s; may chu xu ly TB %.0f ms/khung; vai lech %s mm)' % (round(t), 'quan sat' if st == 0 else ('dang gap' if st == 1 else 'xong'), 1000 * self.ws / max(self.wn, 1), ('%.1f' % (1000 * dv)) if dv == dv else '-'), t)
            self.win = w_; self.wn = 0; self.ws = 0.0
        if st != 0:
            upd = None
            if VONG_KIN and st == 1 and self.last_r is not None and len(row) > 258:
                if self.cl is None: self.cl = Corrector(self.pc.rt.K, self.pc.rt.safe, self.last_r, PAD)
                try: upd = self.cl.on_frame(t, V, q, float(row[258]))
                except Exception: traceback.print_exc(); upd = None
            return ('Dang gap vai' if st == 1 else 'Da gap xong'), upd
        if len(self.gh) < STABLE_N or t < T_MIN: return '', None
        if not geo_ok: return '', None
        if du > TOL_UV: return '', None
        if self.pending: return 'Dang gap vai', None
        if k + 1 > MAX_FOLDS_SERVER: raise RuntimeError('May chu chua ho tro lan gap thu %d' % (k + 1))
        try: INFO.update(vis_chk=check_vision(V, self.uvp, self.pc.last_est, getattr(self.pc, '_pending_dev', 0.0), self.pc.A))     # nhin sai -> DUNG, khong lap ke hoach
        except KiemTraLoi: self.pending = False; raise
        self.pending = True
        try: os.makedirs(LIVE, exist_ok=True); _wr(os.path.join(LIVE, 'planning.flag'), '1')          # bao Simulink DUNG cho: dang lap ke hoach (co the vai phut)
        except Exception: pass
        tmark('May chu: vai on dinh -> bat dau lap ke hoach', t); tp_ = time.time()
        if self.notify:
            try: self.notify(t, 'Dang giai IK')
            except Exception: pass
        import threading; hb_stop = threading.Event()
        def _hb():
            while not hb_stop.is_set():
                try: _wr(os.path.join(LIVE, 'alive.txt'), str(time.time()))
                except Exception: pass
                hb_stop.wait(2.0)
        threading.Thread(target=_hb, daemon=True).start()          # luc lap ke hoach (lau) van bao 'con song' de Simulink khong tuong may chu chet
        try: r = self.pc.plan_from(V, est, uv)
        except Exception:
            hb_stop.set()
            try: os.remove(os.path.join(LIVE, 'planning.flag'))
            except Exception: pass
            raise
        hb_stop.set(); tmark('May chu: lap ke hoach xong (%.0f s)' % (time.time() - tp_), t)
        self.last_r = r; self.cl = None
        return 'Dang gap vai', r

def _replace(src, dst, tries=100):
    """os.replace co thu lai: tren Windows, phan mem diet virus / OneDrive / MATLAB co the giu tep trong giay lat -> PermissionError."""
    for i in range(tries):
        try: os.replace(src, dst); return
        except PermissionError:
            if i == tries - 1: raise
            time.sleep(0.1)

def _wr(path, txt):
    open(path + '.tmp', 'w').write(txt); _replace(path + '.tmp', path)

def compose(im, status):
    bar = np.zeros((28, im.shape[1], 3), np.uint8); cv2.putText(bar, status[:95], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([im, bar])

def show(im, status):
    cv2.imshow('Camera + BiFold (video truc tiep)', compose(im, status)); cv2.waitKey(1)

def gui_run_token():
    try:
        with open(os.path.join(LIVE, 'gui_run_token.txt'), encoding='ascii') as token_file:
            return token_file.read().strip()
    except FileNotFoundError:
        return None


class GuiRunStopped(Exception):
    pass


def serve(model, window=True, text=TEXT0):
    os.makedirs(LIVE, exist_ok=True); print('Dang nap mang + canh...', flush=True); sv = Server(Perception(model, text)); sv.notify = lambda t_, msg_: (_wr(os.path.join(LIVE, 'status.txt'), msg_), show(sv.pc.view, 't=%.1fs | %s' % (t_, msg_)) if window else None); print('May chu san sang. Cho khung hinh tu Simulink trong', LIVE, flush=True); tmark('May chu: nap mang xong, san sang')
    kind = ('BiFold goc - SigLIP-B/16 + LoRA(r=8) + Transformer 8 khoi' if INFO['sig'] else 'U-Net nho (khong phai BiFold goc)')
    _wr(os.path.join(LIVE, 'model.txt'), ('SIG' if INFO['sig'] else 'UNET') + '|' + kind + '|' + INFO['file'] + '|' + INFO['text']); print('=== DANG DUNG: ' + kind + ' (' + INFO['file'] + ') ===', flush=True)
    for f in ('frame.ok', 'resp.ok', 'resp.mat', 'planning.flag'):
        if os.path.exists(os.path.join(LIVE, f)): os.remove(os.path.join(LIVE, f))
    last = 0
    active_token = None

    def check_run():
        if active_token == 'STOP' or gui_run_token() != active_token:
            raise GuiRunStopped()

    sv.pc.check_run = check_run
    while True:
        if time.time() - last > 2: _wr(os.path.join(LIVE, 'alive.txt'), str(time.time())); last = time.time()
        if os.path.exists(os.path.join(LIVE, 'frame.ok')):
            active_token = gui_run_token()
            t0 = time.time(); resp = None
            try:
                row = np.loadtxt(os.path.join(LIVE, 'frame.csv'), delimiter=','); os.remove(os.path.join(LIVE, 'frame.ok'))
                check_run()
                status, r = sv.handle(row, None)
                check_run()
                _wr(os.path.join(LIVE, 'status.txt'), status)
                try:
                    cv2.imwrite(os.path.join(LIVE, 'view_tmp.png'), compose(sv.pc.view, status)); _replace(os.path.join(LIVE, 'view_tmp.png'), os.path.join(LIVE, 'view.png'))
                except Exception: pass
                if window:
                    try: show(sv.pc.view, status)
                    except Exception: window = False; print('Khong mo duoc cua so camera (opencv ban headless?): chi chay ngam.', flush=True)
                if r is not None:
                    resp = dict(Q=r['Q'], G=r['G'], GR=r['GR'], n=np.array([[r['n']]]), est=np.array([r['est']]), uv=r['uv'], err='')
                    if not r.get('upd'): print(f'Ke hoach xong sau {time.time()-t0:.0f}s, vai uoc luong {np.round(r["est"],3)}, {r["n"]} mau', flush=True)
            except GuiRunStopped:
                for f in ('planning.flag', 'resp.ok', 'resp.mat'):
                    try: os.remove(os.path.join(LIVE, f))
                    except FileNotFoundError: pass
            except Exception as e:
                traceback.print_exc(); resp = dict(Q=np.zeros((1, 12)), G=np.zeros((1, 4)), GR=np.zeros((1, 2)), n=np.array([[0]]), est=np.zeros((1, 3)), uv=np.zeros((4, 2)), err=str(e)[:300])
            if resp is not None and active_token == gui_run_token():
                sio.savemat(os.path.join(LIVE, 'resp_tmp.mat'), resp); _replace(os.path.join(LIVE, 'resp_tmp.mat'), os.path.join(LIVE, 'resp.mat')); open(os.path.join(LIVE, 'resp.ok'), 'w').close()
                try: os.remove(os.path.join(LIVE, 'planning.flag'))
                except Exception: pass
        time.sleep(0.05)

if __name__ == '__main__':
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument('--model', default=os.path.join(ROOT, 'bifold', 'ket_qua', 'bifold_sig.pt' if os.path.exists(os.path.join(ROOT, 'bifold', 'ket_qua', 'bifold_sig.pt')) else 'bifold_net.pt')); ap.add_argument('--no-window', action='store_true'); ap.add_argument('--text', default=TEXT0, help='cau lenh tieng Anh (chi dung khi model la bifold_sig.pt)'); a = ap.parse_args(); serve(a.model, not a.no_window, a.text)
