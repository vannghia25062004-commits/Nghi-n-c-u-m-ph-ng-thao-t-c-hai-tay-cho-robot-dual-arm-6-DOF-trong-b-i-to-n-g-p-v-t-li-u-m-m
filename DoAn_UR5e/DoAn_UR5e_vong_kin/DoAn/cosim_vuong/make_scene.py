"""Tao canh cho che do camera trong vong lap: dat vai o (dx, dy, yaw) trong XML + 6 hat kep gan san vao cac dinh goc (8,7,6 / 0,1,2) + file plan_vuong.mat (khong co ke hoach; chi co thong tin hat, dich ly tuong de cham diem, tu the cho).
   python make_scene.py --dx 0.03 --dy 0 --yaw -4 --out ra"""
import os, sys, argparse, numpy as np, scipy.io as sio
import camera_server as C
import export_vuong as E
from fold_task import FoldTask, SIDES
ap = argparse.ArgumentParser(); ap.add_argument('--dx', type=float, default=0.03); ap.add_argument('--dy', type=float, default=0.0); ap.add_argument('--yaw', type=float, default=-4.0); ap.add_argument('--k', type=int, default=0, help='huong gap 0..3: vai (vuong) xoay them 90*k do trong canh -> trong anh y het, nhung cau lenh/huong gap doi (cac hat kep o goc 8,7,6 / 0,1,2 van dung)'); ap.add_argument('--out', default='ra'); ap.add_argument('--net', action='store_true', help='BiFold doc anh canh va quyet dinh diem kep -> hat kep gan dung cho do'); ap.add_argument('--gt', action='store_true', help='test: dung diem ly tuong (labels_world, huong k) thay cho mang'); ap.add_argument('--model', default=None)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
try: os.remove(os.path.join(a.out, 'make_scene_metrics.csv'))
except Exception: pass
try: os.remove(os.path.join(C.LIVE, 'targets.txt'))      # dich cu cua lan chay truoc
except Exception: pass
P = C.nominal_params(a.dx, a.dy, a.yaw)
try: task = FoldTask(P); v0 = task.verts()
except Exception as e:
    raise SystemExit('VI TRI VAI NGOAI TAM VOI CUA ROBOT: dx=%g dy=%g yaw=%g. Don vi: dx, dy theo MET (vd 0.05 chu khong phai 5), yaw theo DO. Khoang nen dung: dx -0.05..0.05, dy -0.1..0.1, yaw -10..10. (%s)' % (a.dx, a.dy, a.yaw, str(e)[:120]))          # vai dat THAT o (dx, dy, yaw); huong gap do cau lenh/BiFold quyet dinh
home = C.nominal_home()                       # tu the cho co dinh (cung tu the camera_server dung de noi vao ke hoach)
if a.net or a.gt:
    mp = a.model or os.path.join(E.ROOT, 'bifold', 'ket_qua', 'bifold_sig.pt' if os.path.exists(os.path.join(E.ROOT, 'bifold', 'ket_qua', 'bifold_sig.pt')) else 'bifold_net.pt')
    pc = C.Perception(mp)
    if a.gt:
        from bifold_common import labels_world, Z_CLOTH
        Lg = labels_world(C.G.BASE_X0 + a.dx, a.dy, a.yaw + 90.0 * a.k)
        uv_gt = pc.cam.proj(np.c_[np.array([Lg['pick_l'], Lg['pick_r'], Lg['place_l'], Lg['place_r']]), np.full(4, Z_CLOTH)])
        pc.pred.predict = lambda img, text=None: uv_gt
    _raw = {}; _p0 = pc.pred.predict
    def _cap(img, text=None):
        u = _p0(img, text); _raw['uv'] = np.array(u, float); return u        # luu diem BiFold doan THO (truoc khi repair_uv) de do sai so that
    pc.pred.predict = _cap; C.LOG_DOAN = False
    _, uv, est = pc.perceive(v0, C.qmeas_from(pc.q_home['l'], pc.q_home['r']), True, None)
    true = (C.G.BASE_X0 + a.dx, a.dy, a.yaw)                                   # tu the vai THAT trong canh (da biet)
    dyaw = ((est[2] - true[2] + 45.0) % 90.0) - 45.0
    k_est = int(round((est[2] - true[2]) / 90.0))                              # HUONG gap do BiFold chon (boi so 90 do); vi tri vai lay tu tu the THAT (mo phong biet chinh xac) de hat kep dung dinh
    log = ['diem anh (u,v) BiFold: %s' % np.round(uv, 1).tolist(), 'uoc luong tu 4 diem: %s' % np.round(est, 3).tolist(), 'tu the that: %s' % np.round(true, 3).tolist(), 'cau lenh: %s' % pc.text, 'mau vai RGB (camera): %s' % np.round(pc.rt.m.flex_rgba[0, :3], 2).tolist()]
    if abs(est[0] - true[0]) > 0.03 or abs(est[1] - true[1]) > 0.03 or abs(((est[2] - true[2] + 45.0) % 90.0) - 45.0) > 6.0: log.append('CANH BAO: BiFold doc anh lech tu the that (>3 cm hoac >6 do)')
    est = (true[0], true[1], true[2] + 90.0 * k_est); log.append('huong gap k=%d (tu BiFold)' % k_est)
    try:      # sai so BiFold so voi DAP AN hinh hoc (tu the that + huong gap k): diem gap L/R, diem tha L/R (mm), truoc khi sua diem tha
        from bifold_common import labels_world as _lw
        _L = _lw(C.G.BASE_X0 + a.dx, a.dy, a.yaw + 90.0 * a.k); _XY = np.array([_L['pick_l'], _L['pick_r'], _L['place_l'], _L['place_r']])
        _e = 1000 * np.linalg.norm((np.c_[_raw['uv'], np.ones(4)] @ pc.A) - _XY, axis=1)
        open(os.path.join(a.out, 'make_scene_metrics.csv'), 'w').write('gap_L_mm,gap_R_mm,tha_L_mm,tha_R_mm,dev_mm,sua,k_bifold\n%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d\n' % (_e[0], _e[1], _e[2], _e[3], C.INFO.get('dev_mm', float('nan')), int(bool(C.INFO.get('fixed', False))), k_est))
        log.append('sai so BiFold so dap an (mm): gap L %.1f R %.1f | tha L %.1f R %.1f | dev %.1f' % (_e[0], _e[1], _e[2], _e[3], C.INFO.get('dev_mm', float('nan'))))
    except Exception as _ex: log.append('khong do duoc sai so BiFold: %s' % _ex)
    idx, T = pc.bead_groups(v0, est)
    log.append('dinh kep trai %s phai %s' % (idx['l'], idx['r']))
    print('\n'.join(log))
    open(os.path.join(a.out, 'make_scene.log'), 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    try:
        import cv2; cv2.imwrite(os.path.join(a.out, 'cam_init.png'), C.compose(pc.view, 'anh canh ban dau (make_scene)'))
    except Exception: pass
else:                                                  # cach cu: huong 1, hat gan san o cac dinh 8,7,6 / 0,1,2
    T = task._targets(v0, task.cloth_frame(v0)); idx = {'l': [8, 7, 6], 'r': [0, 1, 2]}
import json; os.makedirs(C.LIVE, exist_ok=True); json.dump(idx, open(os.path.join(C.LIVE, 'beads.json'), 'w'))      # may chu doc de kiem tra dinh kep
tpl = open(os.path.join(E.ROOT, 'cosim', 'cloth_cosim.xml'), encoding='utf-8').read()
xml, nb = E.build_xml(P, [idx['l'], idx['r'], [], []], v0, tpl); open(os.path.join(a.out, 'cloth_ao.xml'), 'w', encoding='utf-8').write(xml)
import re
c0 = np.array([[float(x) for x in re.search(rf'<body name="bd{b}" pos="([^"]+)"', xml).group(1).split()] for b in range(nb)])
j = {s: int(np.argmin(np.linalg.norm(v0[:, :2] - T[s]['xy'], axis=1))) for s in SIDES}
q12 = C.to12(home['l'][None, :], home['r'][None, :])[0]
sio.savemat(os.path.join(a.out, 'plan_vuong.mat'), dict(t=np.zeros((1, 2)), c_beads=c0.reshape(-1)[None, :], nb=np.array([[nb]]), nv=np.array([[len(v0)]]), q_home=q12[None, :],
    bead_group=np.array([[1, 1, 1, 2, 2, 2]], dtype=float), bead_side=np.array([[1, 2, 1, 2]], dtype=float), verts0=v0,
    idx_l1=np.array([[j['l']]]), idx_r1=np.array([[j['r']]]), tgt_l1=T['l']['xyt'][None, :], tgt_r1=T['r']['xyt'][None, :], pose=np.array([[a.dx, a.dy, a.yaw]]), k=np.array([[a.k]])))
print('Da tao canh', a.out, 'nb', nb, 'idx', j)
