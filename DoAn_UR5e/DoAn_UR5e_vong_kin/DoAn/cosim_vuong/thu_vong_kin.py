# -*- coding: utf-8 -*-
"""Mo phong lai CO-SIM (Simulink + MuJoCo) bang Python de KIEM CHUNG vong kin: chay DUNG may chu camera_server.Server (khong sua gi),
gom: robot thuc thi co tre + lech hieu chuan goc khop, camera do co nhieu/tre/lech, may chu gui ban sua quy dao khi tay dang gap,
Simulink (gia lap camera_plan.m) nhan ban sua sau mot do tre. So sanh VONG HO (VONG_KIN=0) va VONG KIN (VONG_KIN=1) tren CUNG tinh huong.

   python thu_vong_kin.py --seeds 0 1 2 --dq_sigma 0.5          # moi seed: mot tu the vai + mot bo lech hieu chuan + lech camera
   python thu_vong_kin.py --seeds 0 --slip_mm 15                 # them su co vai TRUOT khoi ngon kep luc bat dau mang
BiFold: khong tai SigLIP; thay bang diem kep/tha DUNG + nhieu 0,3 px (nhu test_live.py --gt). Phan con lai la duong that.
"""
import os, sys, re, time, json, argparse, tempfile, numpy as np, mujoco
import camera_server as C, export_vuong as E, vong_kin as VK
from fold_task import SIDES, DT
from bifold_common import labels_world, Z_CLOTH

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, nargs='+', default=[0]); ap.add_argument('--modes', default='open,closed')
ap.add_argument('--dq_sigma', type=float, default=0.5, help='do lech chuan cua lech hieu chuan moi khop (do)')
ap.add_argument('--dq_matlab', action='store_true', help='dung dung EXEC_DQ mac dinh trong camera_plan.m')
ap.add_argument('--tau', type=float, default=0.05, help='do tre dong hoc that cua co cau chap hanh (s)')
ap.add_argument('--slip_mm', type=float, default=0.0, help='vai truot khoi ngon kep luc bat dau mang (mm, huong ngau nhien)')
ap.add_argument('--dx', type=float, default=None); ap.add_argument('--dy', type=float, default=None); ap.add_argument('--yaw', type=float, default=None)
ap.add_argument('--out', default=None)
a = ap.parse_args()
LIVE = tempfile.mkdtemp(prefix='live_'); C.LIVE = LIVE                       # khong dung vao thu muc live/ that
tpl = open(os.path.join(E.ROOT, 'cosim', 'cloth_cosim.xml'), encoding='utf-8').read()


class StubPred:
    """Thay mang BiFold: tra ve 4 diem anh DUNG (+ nhieu 0,3 px)."""
    def __init__(self, A): self.A = A; self.sig = False; self.ncls = 0; self.uv = None; self.rng = np.random.default_rng(1)
    def predict(self, img, text=None): return self.uv + self.rng.normal(0, 0.3, self.uv.shape)


def run_case(seed, closed):
    rng = np.random.default_rng(1000 + seed)
    dx, dy, yaw = (a.dx if a.dx is not None else rng.uniform(-0.04, 0.04)), (a.dy if a.dy is not None else rng.uniform(-0.08, 0.08)), (a.yaw if a.yaw is not None else rng.uniform(-8, 8))
    dq = rng.normal(0, a.dq_sigma, 12)                                         # lech hieu chuan (do), robot that
    if a.dq_matlab: dq = np.array([0.8, -0.6, 0.5, 0.3, -0.4, 0.5, -0.7, 0.5, -0.9, -0.3, 0.6, -0.4])
    slip_dir = rng.normal(size=2); slip_dir /= np.linalg.norm(slip_dir)
    C.VONG_KIN = closed
    # ---- canh (giong make_scene.py --gt)
    P = C.nominal_params(dx, dy, yaw); task = C.FoldTask(P); v0 = task.verts()
    C.load_model = lambda p: StubPred(None)
    pc = C.Perception.__new__(C.Perception); pc.pred = StubPred(None); pc.text = C.TEXT0; pc.sig = False
    pc.rt = C.FoldTask(C.nominal_params()); pc.cam = C.Cam(pc.rt); pc.q_home = C.nominal_home()
    # phep doi pixel -> ban (xap xi affine tu phep chieu cua camera)
    g = np.array([[x, y, Z_CLOTH] for x in np.linspace(0.2, 0.5, 7) for y in np.linspace(-0.2, 0.2, 7)]); uvg = pc.cam.proj(g)
    pc.A = np.linalg.lstsq(np.c_[uvg, np.ones(len(uvg))], g[:, :2], rcond=None)[0]; pc.pred.A = pc.A
    Lg = labels_world(C.G.BASE_X0 + dx, dy, yaw); pc.pred.uv = pc.cam.proj(np.c_[np.array([Lg['pick_l'], Lg['pick_r'], Lg['place_l'], Lg['place_r']]), np.full(4, Z_CLOTH)])
    true = (C.G.BASE_X0 + dx, dy, yaw); idx, T = pc.bead_groups(v0, true)
    json.dump(idx, open(os.path.join(LIVE, 'beads.json'), 'w'))
    xml, nb = E.build_xml(P, [idx['l'], idx['r'], [], []], v0, tpl); xp = os.path.join(LIVE, 'cloth_ao.xml'); open(xp, 'w', encoding='utf-8').write(xml)
    m = mujoco.MjModel.from_xml_path(xp); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    adr = [[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'bd{b}_{x}')] for x in 'xyz'] for b in range(nb)]
    padr = [[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'bd{b}_{x}')] for x in 'xyz'] for b in range(nb)]
    c0 = np.array([m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'bd{b}')] for b in range(nb)])
    groups = [0, 0, 0, 1, 1, 1]; side_of = ['l', 'l', 'l', 'r', 'r', 'r']
    sv = C.Server(pc); K = pc.rt.K; ex = VK.ExecModel(a.tau, dq); dt_p = m.opt.timestep; off = [None] * nb; gp = [False] * nb
    qh = C.qmeas_from(pc.q_home['l'], pc.q_home['r'])
    state = dict(t=0.0, qex=ex.step(qh, 0.0))

    def tcp_of(q12):
        q = np.radians(q12); return {'l': K.fk('l', q[:6])[0], 'r': K.fk('r', q[6:12])[0]}

    def phys(q_cmd, gflag, slip_now=None):
        qex = ex.step(q_cmd, state['t']); state['qex'] = qex; tc = tcp_of(qex); state['tcp'] = tc
        for b in range(nb):
            on = bool(gflag[groups[b]] > 0.5); p = tc[side_of[b]]; pos = c0[b] + d.qpos[padr[b]]
            if on and not gp[b]: off[b] = pos - p
            gp[b] = on
            if slip_now is not None and on and side_of[b] == slip_now[0]: off[b] = off[b] + slip_now[1]
            d.ctrl[3 * b:3 * b + 3] = (E.KP * (p + off[b] - c0[b] - d.qpos[padr[b]]) - E.KD * d.qvel[adr[b]]) if on else 0
        mujoco.mj_step(m, d); state['t'] += dt_p

    for _ in range(int(0.4 / dt_p)): phys(qh, [0, 0])
    # ---- pha quan sat: den khi may chu kich hoat (khung 0,1 s)
    r = None; nsub = int(round(0.1 / dt_p)); nfr = 0; tw = time.time()
    while r is None and state['t'] < 14:
        for _ in range(nsub): phys(qh, [0, 0])
        row = np.r_[state['t'], 0, 0, d.flexvert_xpos.reshape(-1).copy(), state['qex']]
        status, r = sv.handle(row, None); nfr += 1
    if r is None: raise RuntimeError('may chu khong kich hoat')
    t_plan = time.time() - tw
    for _ in range(nsub): phys(qh, [0, 0])                                   # Simulink cho 1 khung truoc khi nhan ke hoach
    t0 = state['t']; Qt = r['Q'].copy(); Gt = r['G'].copy(); n = r['n']
    sv.last_r = r
    info = r['plan']['info']; pend = []; n_apply = 0
    slip_done = False; t_end = t0 + n * DT + 0.5; next_fr = t0 + 0.1
    log = dict(trk=[])
    ref_tcp = {s: np.array([K.fk(s, np.radians(q))[0] for q in (Qt[:, :6] if s == 'l' else Qt[:, 6:])]) for s in SIDES}
    ph = ['base'] * (n - len(r['plan']['phases']) - C.PAD) + list(r['plan']['phases']) + ['pad'] * C.PAD
    while state['t'] < t_end:
        k = (state['t'] - t0) / DT; k = min(max(k, 0), n - 1.001); k0 = int(k); f = k - k0
        q_cmd = Qt[k0] * (1 - f) + Qt[k0 + 1] * f; gfl = Gt[k0]
        slip_now = None
        if a.slip_mm > 0 and not slip_done and ph[min(k0, n - 1)] == 'carry':
            slip_now = ('l', 0.001 * a.slip_mm * slip_dir[:2]); slip_done = True; slip_now = (slip_now[0], np.r_[slip_now[1], 0.0])
        phys(q_cmd, gfl, slip_now)
        log['trk'].append([np.linalg.norm(state['tcp'][s] - ref_tcp[s][k0]) for s in SIDES])
        if state['t'] >= next_fr:
            next_fr += 0.1
            row = np.r_[state['t'], 1, 0, d.flexvert_xpos.reshape(-1).copy(), state['qex'], t0]; tc_ = time.time()
            status, upd = sv.handle(row, None)
            if upd is not None and upd.get('upd'): pend.append((state['t'] + (time.time() - tc_) + 0.15, upd))      # tre xu ly that + tre doc file cua Simulink
        while pend and pend[0][0] <= state['t']:
            u = pend.pop(0)[1]; Qt = u['Q'].copy(); n_apply += 1
    v1 = d.flexvert_xpos.reshape(-1, 3).copy()
    err = {s: 1000 * float(np.linalg.norm(v1[info[s]['idx'], :2] - info[s]['plan_xy'])) for s in info if s in SIDES}
    trk = 1000 * np.array(log['trk']); i1 = np.array([i for i, p in enumerate(ph[:n])]);
    res = dict(seed=seed, closed=closed, pose=(round(dx, 3), round(dy, 3), round(yaw, 1)), err_l=err['l'], err_r=err['r'], trk_rms=float(np.sqrt((trk ** 2).mean())), trk_max=float(trk.max()),
               n_upd=(sv.cl.n_upd if getattr(sv, 'cl', None) else 0), n_rej=(sv.cl.n_rej if getattr(sv, 'cl', None) else 0), t_plan=t_plan, dq_max=float(np.abs(dq).max()))
    return res


rows = []
for sd in a.seeds:
    for mode in a.modes.split(','):
        t1 = time.time(); r = run_case(sd, mode == 'closed'); r['t'] = time.time() - t1; rows.append(r)
        print('seed %d %-6s pose %s | sai so diem tha so voi ke hoach: trai %.1f phai %.1f mm | TCP lech RMS %.1f max %.1f mm | %d ban sua (tu choi %d) | %.0f s'
              % (r['seed'], 'VONG KIN' if r['closed'] else 'VONG HO', r['pose'], r['err_l'], r['err_r'], r['trk_rms'], r['trk_max'], r['n_upd'], r['n_rej'], r['t']), flush=True)
if a.out: json.dump(rows, open(a.out, 'w'), indent=1)
for md in (False, True):
    R = [x for x in rows if x['closed'] == md]
    if R:
        e = np.array([[x['err_l'], x['err_r']] for x in R]).ravel(); print('%-9s: %d tinh huong | sai so TB %.1f mm, lon nhat %.1f mm | dat (<40 mm): %d/%d' % ('VONG KIN' if md else 'VONG HO', len(R), e.mean(), e.max(), int((np.array([max(x['err_l'], x['err_r']) for x in R]) < 40).sum()), len(R)))
