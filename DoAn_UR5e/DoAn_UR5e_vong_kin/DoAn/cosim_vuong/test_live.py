"""Kiem tra Python cua che do camera-trong-vong-lap: mo phong lai Simulink (XML + hat + PD) -> tai T_CAM lay 81 dinh -> may chu (camera+BiFold+planner) -> noi ke hoach -> cham diem.
   python test_live.py --dx 0.02 --dy 0.06 --yaw -7"""
import os, sys, argparse, time, numpy as np, scipy.io as sio, subprocess
import camera_server as C, export_vuong as E
from fold_task import SIDES, DT
import mujoco
ap = argparse.ArgumentParser(); ap.add_argument('--dx', type=float, default=0.03); ap.add_argument('--dy', type=float, default=0.0); ap.add_argument('--yaw', type=float, default=-4.0); ap.add_argument('--k', type=int, default=0); ap.add_argument('--dir', type=int, default=0, help='huong gap theo GIAO DIEN 1..4 (ghi cau lenh tuong ung vao live/text.txt, giong nhu giao_dien_vuong.m)'); ap.add_argument('--gt', action='store_true', help='thay mang bang diem kep/tha dung (chi de thu duong ong khi khong co SigLIP)'); ap.add_argument('--out', default='/tmp/w/tl'); ap.add_argument('--tcam', type=float, default=1.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
PHR = ['fold the cloth in half from the top edge to the bottom edge', 'fold the cloth in half from the bottom edge to the top edge', 'fold the cloth in half from the left edge to the right edge', 'fold the cloth in half from the right edge to the left edge']
if a.dir: os.makedirs(C.LIVE, exist_ok=True); open(os.path.join(C.LIVE, 'text.txt'), 'w').write(PHR[a.dir - 1])
subprocess.run([sys.executable, 'make_scene.py', '--dx', str(a.dx), '--dy', str(a.dy), '--yaw', str(a.yaw), '--k', str(a.k), '--out', a.out] + (['--gt'] if a.gt else (['--net'] if a.dir else [])), check=True, stdout=subprocess.DEVNULL)
M = sio.loadmat(os.path.join(a.out, 'plan_vuong.mat')); xp = os.path.join(a.out, 'cloth_ao.xml'); nb = int(M['nb'][0, 0])
# 1+2) mo phong, moi 0.25 s gui 1 khung (81 dinh + 14 goc khop) cho may chu; may chu tu quyet dinh khi nao vai dung yen
m = mujoco.MjModel.from_xml_path(xp); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
t0 = time.time(); pc = C.Perception(os.path.join(E.ROOT, 'bifold', 'ket_qua', 'bifold_net.pt')); 
if a.gt:
    from bifold_common import labels_world, Z_CLOTH
    Lg = labels_world(C.G.BASE_X0 + a.dx, a.dy, a.yaw + 90.0 * a.k); rng_ = np.random.default_rng(0)
    uv_gt = pc.cam.proj(np.c_[np.array([Lg['pick_l'], Lg['pick_r'], Lg['place_l'], Lg['place_r']]), np.full(4, Z_CLOTH)])
    pc.pred.predict = lambda img, text=None: uv_gt + rng_.normal(0, 0.3, uv_gt.shape)
sv = C.Server(pc); print('nap', round(time.time() - t0), 's')
q14 = C.qmeas_from(pc.q_home['l'], pc.q_home['r']); r = None; nstep = int(0.25 / m.opt.timestep); t = 0.0; t0 = time.time(); nfr = 0
while r is None and t < 12:
    for _ in range(nstep): d.ctrl[:] = 0; mujoco.mj_step(m, d)
    t += 0.25; row = np.r_[t, 0, 0, d.flexvert_xpos.reshape(-1).copy(), q14]
    status, r = sv.handle(row, os.path.join(a.out, 'cam_live.png')); nfr += 1
    if nfr % 4 == 0 or r is not None: print(' ', status, flush=True)
if r is None: raise SystemExit('may chu khong kich hoat gap')
t_trig = t; print('KICH HOAT luc t=%.2fs (%d khung), xu ly+lap ke hoach %d s, est %s' % (t_trig, nfr, round(time.time() - t0), np.round(r['est'], 3)))
# 3) noi: giu nhan tu the cho trong T_CAM roi ke hoach
K = pc.rt.K; nh = int(round(t_trig / DT)); Qlf, Qrf = r['Qr']
ql = np.vstack([np.repeat(pc.q_home['l'][None, :], nh, 0), Qlf]); qr = np.vstack([np.repeat(pc.q_home['r'][None, :], nh, 0), Qrf])
tcp = {'l': np.array([K.fk('l', q)[0] for q in ql]), 'r': np.array([K.fk('r', q)[0] for q in qr])}
Gf = np.vstack([np.zeros((nh, 4)), r['G']]); N = len(ql)
A = dict(t=np.arange(N) * DT, pl=tcp['l'], pr=tcp['r'], gl1=Gf[:, 0], gr1=Gf[:, 1], gl2=Gf[:, 2], gr2=Gf[:, 3])
groups = [('gl1', 'l')] * 3 + [('gr1', 'r')] * 3
Vend = E.replay(xp, A, nb, groups)
e = {}; tg_l = []; tg_r = []
for s, k in (('l', 'idx_l1'), ('r', 'idx_r1')):
    j = int(M[k][0, 0]); tg = M['tgt_l1' if s == 'l' else 'tgt_r1'][0]; w_ = np.loadtxt(os.path.join(C.LIVE, 'targets.txt')) if os.path.exists(os.path.join(C.LIVE, 'targets.txt')) else None; tg = (w_[0:2] if s == 'l' else w_[2:4]); (tg_l if s == 'l' else tg_r).extend(list(tg[:2])) if (w_ is not None and int(w_[4 if s == 'l' else 5]) == j) else tg; e[s] = 1000 * float(np.linalg.norm(Vend[j, :2] - tg))
print('SAI SO GOC trai %.1f mm, phai %.1f mm -> %s' % (e['l'], e['r'], 'DAT' if max(e.values()) < 40 else 'KHONG DAT'))

_V0 = M['verts0']; _pose = M['pose'][0]; _th = np.radians(_pose[2] + 90.0 * a.k); _u = np.array([np.cos(_th), np.sin(_th)]); _c = np.array([C.G.BASE_X0 + _pose[0], _pose[1]])
_a = (_V0[:, :2] - _c) @ _u; _f = np.where(_a < -1e-6)[0]; _ideal = _V0[_f, :2] - 2 * _a[_f, None] * _u
_err = 1000 * np.linalg.norm(Vend[_f, :2] - _ideal, axis=1)
print('METRIC mean %.1f max %.1f mm (so voi gap doi ly tuong, %d dinh nua gap) | do ngan cua dich: l %.1f r %.1f mm' % (_err.mean(), _err.max(), len(_f), 1000 * np.linalg.norm(np.array(tg_l[:2]) - (_V0[int(M['idx_l1'][0,0]), :2] - 2 * _a[int(M['idx_l1'][0,0])] * _u)), 1000 * np.linalg.norm(np.array(tg_r[:2]) - (_V0[int(M['idx_r1'][0,0]), :2] - 2 * _a[int(M['idx_r1'][0,0])] * _u))))
for s, k in (('l', 'idx_l1'), ('r', 'idx_r1')):
    j = int(M[k][0, 0]); tg = M['tgt_l1' if s == 'l' else 'tgt_r1'][0]; print(s, 'dinh', j, 'dau', np.round(M['verts0'][j, :2], 3), 'cuoi', np.round(Vend[j, :2], 3), 'dich', np.round(tg[:2], 3), 'tcp_fin', np.round(tcp[s][-1], 3), 'tcp_min_y', np.round(tcp[s][:, 1].min(), 3), 'max_y', np.round(tcp[s][:, 1].max(), 3))
print('DAI KE HOACH (s): %.1f, ket thuc luc t=%.1f s' % (N * DT, N * DT))
