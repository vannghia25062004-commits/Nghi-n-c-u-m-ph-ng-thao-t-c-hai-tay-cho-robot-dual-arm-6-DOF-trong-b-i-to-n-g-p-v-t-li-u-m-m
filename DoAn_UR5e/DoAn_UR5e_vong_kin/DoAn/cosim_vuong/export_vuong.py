"""Xuat ke hoach GAP DOI VAI VUONG (1 lan gap) cho Simulink: camera chup vai -> mang BiFold doan diem kep/tha -> planner + IK -> goc khop.
   python export_vuong.py --dx 0.03 --dy 0.0 --yaw -4 --mode net --out ra
   --mode net: planner chi biet khung vai do MANG uoc luong tu anh (khong doc toa do vai that).  --mode gt: doi chung (doc vai that).
Giu vai: moi dinh bi kep co 1 hat nhe (rang buoc connect 1 diem) keo bang PD (giong cosim_ao). Kiem tra truoc bang Python voi dung XML + hat + PD cua Simulink.
Tao: plan_vuong.mat, cloth_ao.xml, cam_lan1.png, ket_qua_python.json"""
import argparse, os, sys, json, re, numpy as np, mujoco, scipy.io as sio, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'bifold')); sys.path.insert(0, os.path.join(ROOT, 'rl_gapvai')); sys.path.insert(0, os.path.join(ROOT, 'dean_yumi'))
from bifold_common import G, Cam, HALF, pose_from_picks
from bifold_load import load_model
from bifold_common import PHRASE
from fold_task import FoldTask, TaskParams, DT, SIDES
KP, KD, BEAD_M = float(os.environ.get('KP', 750)), float(os.environ.get('KD', 6)), 0.002

def cloth_rgba():
    """Mau vai do giao dien ghi (live/color.txt): dung cho CA anh camera lan canh MuJoCo/Simulink de hai ben dong bo; khong co file -> do mac dinh."""
    try: c = [float(x) for x in open(os.path.join(HERE, 'live', 'color.txt'), encoding='utf-8').read().split()[:3]]
    except (OSError, ValueError): c = [0.85, 0.2, 0.2]
    if len(c) != 3: c = [0.85, 0.2, 0.2]
    return '%.3f %.3f %.3f 1' % tuple(c)

def build_xml(p, idxs, V, tpl):
    mass = p.areal_mass * p.cloth_side ** 2; B = p.areal_mass * 9.81 * p.bend_len ** 3; E = 12 * B / p.thickness ** 3
    flex = (f'    <flexcomp name="cloth" type="grid" dim="2" count="{p.cells+1} {p.cells+1} 1" spacing="{p.cloth_side/p.cells} {p.cloth_side/p.cells} {p.cloth_side/p.cells}" pos="{p.cloth_x} {p.cloth_y} 0.01"\n'
            f'              quat="{np.cos(np.radians(p.cloth_yaw_deg)/2):.8f} 0 0 {np.sin(np.radians(p.cloth_yaw_deg)/2):.8f}" mass="{mass}" radius="0.002" rgba="{cloth_rgba()}">\n'
            f'      <elasticity young="{E}" poisson="0" thickness="{p.thickness}" damping="0.01" elastic2d="both"/>\n'
            f'      <contact selfcollide="auto" internal="false" friction="1.0 0.005 0.0001"/>\n    </flexcomp>\n')
    x = re.sub(r'    <flexcomp.*?</flexcomp>\n', lambda m: flex, tpl, flags=re.S)
    beads = eqs = acts = sens = ''; b = 0
    for ids in idxs:
        for vi in ids:
            pos = V[vi]
            beads += (f'    <body name="bd{b}" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}">\n'
                      f'      <joint name="bd{b}_x" type="slide" axis="1 0 0" damping="0" armature="0"/><joint name="bd{b}_y" type="slide" axis="0 1 0" damping="0" armature="0"/><joint name="bd{b}_z" type="slide" axis="0 0 1" damping="0" armature="0"/>\n'
                      f'      <geom type="sphere" size="0.004" mass="{BEAD_M}" contype="0" conaffinity="0" rgba="0.2 0.4 0.9 1"/>\n    </body>\n')
            eqs += f'    <connect body1="bd{b}" body2="cloth_{vi}" anchor="0 0 0"/>\n'
            for a in 'xyz': acts += f'    <motor name="f{b}_{a}" joint="bd{b}_{a}"/>\n'
            for a in 'xyz': sens += f'    <jointpos name="pb{b}_{a}" joint="bd{b}_{a}"/>\n'
            for a in 'xyz': sens += f'    <jointvel name="wb{b}_{a}" joint="bd{b}_{a}"/>\n'
            b += 1
    x = re.sub(r'    <body name="bead_l".*?</worldbody>', lambda m: beads + '  </worldbody>', x, flags=re.S)
    x = re.sub(r'  <equality>.*?</equality>', lambda m: '  <equality>\n' + eqs + '  </equality>', x, flags=re.S)
    x = re.sub(r'  <actuator>.*?</actuator>', lambda m: '  <actuator>\n' + acts + '  </actuator>', x, flags=re.S)
    vs = ''.join(f'    <framepos name="v{i}" objtype="body" objname="cloth_{i}"/>\n' for i in range((p.cells + 1) ** 2))
    x = re.sub(r'  <sensor>.*?</sensor>', lambda m: '  <sensor>\n' + vs + sens + '  </sensor>', x, flags=re.S)
    return x, b

def pick_idx(task, plan, v_pre):
    idx = {}
    for i, evs in plan['events'].items():
        for ev, s in evs:
            if ev != 'grasp': continue
            tcp = task.K.fk(s, plan['Q'][s][i])[0]; dist = np.linalg.norm(v_pre - tcp, axis=1)
            off = np.abs((v_pre[:, :2] - tcp[:2]) @ np.asarray(plan['pinch_axis'][s])[:2]); dist = np.where(off < task.p.pinch_w, dist, 1e9)
            idx[s] = [int(j) for j in np.argsort(dist)[:task.p.grip_k_fwd]]
    return idx

def plan_arrays(task, plan):
    N = len(plan['Q']['l']); tcp = {s: np.array([task.K.fk(s, q)[0] for q in plan['Q'][s]]) for s in SIDES}
    g = {s: np.zeros(N) for s in SIDES}; gi, ri = {}, {}
    for i, evs in plan['events'].items():
        for ev, s in evs: (gi if ev == 'grasp' else ri)[s] = i
    for s in SIDES: g[s][gi[s]:ri[s]] = 1.0
    return tcp, g

def replay(xml_path, A, nb, groups, settle=0.4):
    m = mujoco.MjModel.from_xml_path(xml_path); d = mujoco.MjData(m)
    adr = [[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'bd{b}_{a}')] for a in 'xyz'] for b in range(nb)]
    padr = [[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'bd{b}_{a}')] for a in 'xyz'] for b in range(nb)]
    c0 = np.array([m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'bd{b}')] for b in range(nb)]); mujoco.mj_forward(m, d)
    for _ in range(int(settle / m.opt.timestep)): d.ctrl[:] = 0; mujoco.mj_step(m, d)
    n = int(round(DT / m.opt.timestep)); off = [None] * nb
    for i in range(len(A['t']) - 1):
        for k in range(n):
            f = k / n
            for b in range(nb):
                col, s = groups[b]; tc = A['pl'] if s == 'l' else A['pr']; p = tc[i] + f * (tc[i + 1] - tc[i]); on = A[col][i] > 0.5; pos = c0[b] + d.qpos[padr[b]]
                if on and off[b] is None: off[b] = pos - p
                if not on: off[b] = None
                d.ctrl[3 * b:3 * b + 3] = KP * (p + off[b] - c0[b] - d.qpos[padr[b]]) - KD * d.qvel[adr[b]] if on else 0
            mujoco.mj_step(m, d)
    return d.flexvert_xpos.reshape(-1, 3).copy()

def overlay(img, uv, path):
    im = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    for j, (u_, v_) in enumerate(uv): cv2.circle(im, (int(u_ * 4), int(v_ * 4)), 10, [(0, 255, 0), (255, 255, 0), (0, 128, 255), (255, 0, 255)][j], 2)
    cv2.imwrite(path, im)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dx', type=float, default=0.03); ap.add_argument('--dy', type=float, default=0.0); ap.add_argument('--yaw', type=float, default=-4.0)
    ap.add_argument('--mode', default='net', choices=['gt', 'net']); ap.add_argument('--model', default=os.path.join(ROOT, 'bifold', 'ket_qua', 'bifold_net.pt'))
    ap.add_argument('--text', default=PHRASE['down'][0]); ap.add_argument('--out', default='ra'); ap.add_argument('--tpl', default=os.path.join(ROOT, 'cosim', 'cloth_cosim.xml'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tpl = open(a.tpl, encoding='utf-8').read()
    P = TaskParams(cloth_yaw_deg=a.yaw, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); P.cloth_x += a.dx + (G.BASE_X0 - G.FT_X0); P.cloth_y += a.dy
    task = FoldTask(P); v0 = task.verts(); T_t = task._targets(v0, task.cloth_frame(v0)); res = {'pose': [a.dx, a.dy, a.yaw], 'mode': a.mode}
    cam = Cam(task); img = cam.render(); uv = np.zeros((4, 2))
    if a.mode == 'net':
        pred = load_model(a.model); uv = pred.predict(img, a.text)
        xy = np.c_[uv, np.ones(4)] @ pred.A; cx, cy, yaw_e = pose_from_picks(xy[0], xy[1], xy[2], xy[3])
        th = np.radians(yaw_e); u = np.array([np.cos(th), np.sin(th)]); n = np.array([-np.sin(th), np.cos(th)]); c = np.array([cx, cy])
        fr = dict(theta=th, u=u, n=n, a0=c @ u - HALF, a1=c @ u + HALF, b0=c @ n - HALF, b1=c @ n + HALF); fr.update(b0_all=fr['b0'], b1_all=fr['b1'], a0_all=fr['a0'], a1_all=fr['a1'])
        task.cloth_frame = lambda v=None, fr=fr: fr
        res['bifold_pick_err_mm'] = round(1000 * max(np.linalg.norm(xy[0] - T_t['l']['xy']), np.linalg.norm(xy[1] - T_t['r']['xy'])), 1)
        res['bifold_uv'] = np.round(uv, 1).tolist()
    plan = task.plan_fold('fwd'); idx = pick_idx(task, plan, v0); tcp, g = plan_arrays(task, plan); PAD = 50                       # them 1 s giu yen o cuoi de vai on dinh sau khi tha
    qL = np.vstack([plan['Q']['l'], np.repeat(plan['Q']['l'][-1:], PAD, 0)]); qR = np.vstack([plan['Q']['r'], np.repeat(plan['Q']['r'][-1:], PAD, 0)])
    tcp = {s: np.vstack([tcp[s], np.repeat(tcp[s][-1:], PAD, 0)]) for s in SIDES}; g = {s: np.r_[g[s], np.zeros(PAD)] for s in SIDES}
    plan['Q'] = {'l': qL, 'r': qR}; N = len(qL); t = np.arange(N) * DT
    A = dict(t=t, pl=tcp['l'], pr=tcp['r'], gl1=g['l'], gr1=g['r'], gl2=np.zeros(N), gr2=np.zeros(N))
    xml, nb = build_xml(P, [idx['l'], idx['r'], [], []], v0, tpl); xp = os.path.join(a.out, 'cloth_ao.xml'); open(xp, 'w', encoding='utf-8').write(xml)
    groups = [('gl1', 'l')] * len(idx['l']) + [('gr1', 'r')] * len(idx['r']); Vend = replay(xp, A, nb, groups)
    e = {}
    for s in SIDES:
        j = int(np.argmin(np.linalg.norm(v0[:, :2] - T_t[s]['xy'], axis=1))); e[s] = (j, 1000 * float(np.linalg.norm(Vend[j, :2] - T_t[s]['xyt'])))
    res['err_l_mm'] = round(e['l'][1], 1); res['err_r_mm'] = round(e['r'][1], 1); res['ok'] = bool(max(e['l'][1], e['r'][1]) < 40); res['T'] = float(t[-1]); res['N'] = N
    c0 = np.array([[float(x) for x in re.search(rf'<body name="bd{b}" pos="([^"]+)"', xml).group(1).split()] for b in range(nb)])
    sio.savemat(os.path.join(a.out, 'plan_vuong.mat'), dict(t=t[None, :], ql=plan['Q']['l'], qr=plan['Q']['r'], pl=tcp['l'], pr=tcp['r'],
        gl=np.maximum(A['gl1'], A['gl2'])[None, :], gr=np.maximum(A['gr1'], A['gr2'])[None, :],
        gflags=np.c_[t, A['gl1'], A['gr1'], A['gl2'], A['gr2']], c_beads=c0.reshape(-1)[None, :], nb=np.array([[nb]]), nv=np.array([[len(v0)]]),
        bead_group=np.concatenate([np.full(len(ids), k + 1) for k, ids in enumerate([idx['l'], idx['r']])])[None, :].astype(float), bead_side=np.array([[1, 2, 1, 2]], dtype=float),
        t_split=np.array([[t[-1]]]), verts0=v0, n_split=np.array([[N]]),
        idx_l1=np.array([[e['l'][0]]]), idx_r1=np.array([[e['r'][0]]]), tgt_l1=T_t['l']['xyt'][None, :], tgt_r1=T_t['r']['xyt'][None, :]))
    overlay(img, uv, os.path.join(a.out, 'cam_lan1.png')); json.dump(res, open(os.path.join(a.out, 'ket_qua_python.json'), 'w'), indent=1); print(res)
