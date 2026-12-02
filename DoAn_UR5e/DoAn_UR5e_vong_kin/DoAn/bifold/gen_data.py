"""Sinh du lieu cho mang kieu BiFold: anh camera tren ban + nhan pick/place (2 tay) trong MuJoCo.
   python gen_data.py --n 1500 --seed 0 --out data_train.npz
Moi mau: vai o tu the ngau nhien (trong vung BIFOLD_RANGE: vung muc tieu +- bien du), mau vai ngau nhien, anh 160x120; nhan = 4 diem (pick_l, pick_r, place_l, place_r)
theo pixel va theo toa do ban (m), cung (dx, dy, yaw)."""
import argparse, time, numpy as np
from bifold_common import *
from fold_task import FoldTask, TaskParams

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=100); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='data.npz'); ap.add_argument('--ready', nargs='*', default=[], help='file(s) ready_*.npz tu precompute_ready.py: dat hai tay o tu the san sang theo tu the vai (tay che mot phan vai nhu luc chay that)'); ap.add_argument('--preview', default=''); ap.add_argument('--home', action='store_true', help='hai tay o TU THE CHO CO DINH (nominal_home) nhu luc camera chup trong co-sim Simulink'); ap.add_argument('--multi', action='store_true', help='4 cau lenh (huong gap): vai xoay them 90*k do, nhan theo huong gap')
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
P = TaskParams(cloth_yaw_deg=0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); P.cloth_x += G.BASE_X0 - G.FT_X0
task = FoldTask(P); cam = Cam(task); m = task.m
RD = None
HOME = None
if a.home:
    _P0 = TaskParams(cloth_yaw_deg=-4.0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); _P0.cloth_x += 0.03 + (G.BASE_X0 - G.FT_X0)
    HOME = nominal_home(_P0)        # CUNG ham voi camera_server.nominal_home() (bifold_common.nominal_home)
    print('tay o tu the cho co dinh')
if a.ready:
    Z = [np.load(f) for f in a.ready]; RD = {k: np.concatenate([z[k] for z in Z]) for k in ('pose', 'ql', 'qr', 'Rl', 'Rr')}
    RNG = G.BIFOLD_RANGE; SC = np.array([RNG[k][1] - RNG[k][0] for k in ('dx', 'dy', 'yaw')])
    from fold_task import tool_R, Rz, SIDES as _S
    from bifold_common import labels_world as _lw
    print('ready poses', len(RD['pose']))

def instruction(uv, rng): return phrase_from_uv(uv, int(rng.integers(4)))

def place_arms(cx, cy, dx, dy, yaw):
    """Dat hai tay o tu the san sang gan dung: IK cuc bo tu nghiem cua o luoi gan nhat (tay nam tren diem kep, z = z_carry)."""
    j = int(np.argmin((((RD['pose'] - [dx, dy, yaw]) / SC) ** 2).sum(1)))
    L = _lw(cx, cy, yaw); dth = np.radians(yaw - RD['pose'][j, 2])
    for s, pk, qk, Rk in (('l', 'pick_l', 'ql', 'Rl'), ('r', 'pick_r', 'qr', 'Rr')):
        q0 = RD[qk][j]; pt = np.array([L[pk][0], L[pk][1], task.p.z_carry]); R = Rz(dth) @ RD[Rk][j]
        q, ok, *_ = task.K.ik(s, pt, R, q0, q_ref=q0, max_iter=300)
        q = q if ok else q0
        task.d.qpos[task.K.qadr[s]] = q
imgs, uvs, xys, poses, texts = [], [], [], [], []
t0 = time.time()
while len(imgs) < a.n:
    p_ = G.sample_pose_in(rng, G.BIFOLD_RANGE); dx, dy, yaw = p_["dx"], p_["dy"], p_["yaw"]
    kdir = int(rng.integers(4)) if a.multi else 0; yaw = yaw + 90.0 * kdir      # vai vuong: xoay 90 do nhin giong het, chi khac huong gap
    cx, cy = G.BASE_X0 + dx, dy
    col = rng.uniform(0.15, 0.95, 3); col[rng.integers(3)] = rng.uniform(0.6, 1.0)       # mau vai ngau nhien
    m.flex_rgba[0, :3] = col
    set_cloth(task, cx, cy, yaw)
    if HOME is not None:
        for s_ in ('l', 'r'): task.d.qpos[task.K.qadr[s_]] = HOME[s_]
        mujoco.mj_forward(m, task.d)
    if RD is not None: place_arms(cx, cy, dx, dy, yaw); mujoco.mj_forward(m, task.d)
    L = labels_world(cx, cy, yaw)
    xy = np.array([L['pick_l'], L['pick_r'], L['place_l'], L['place_r']])
    uv = cam.proj(np.c_[xy, np.full(4, Z_CLOTH)])
    if uv[:, 0].min() < 3 or uv[:, 0].max() > IMG_W - 3 or uv[:, 1].min() < 3 or uv[:, 1].max() > IMG_H - 3: continue
    imgs.append(cam.render()); uvs.append(uv); xys.append(xy); poses.append([dx, dy, yaw]); texts.append(instruction(uv, rng))
    if len(imgs) % 100 == 0: print(len(imgs), 'mau, %.0f s' % (time.time() - t0), flush=True)
np.savez_compressed(a.out, img=np.array(imgs, np.uint8), uv=np.array(uvs, np.float32), xy=np.array(xys, np.float32), pose=np.array(poses, np.float32), text=np.array(texts))
if a.preview:
    import cv2
    k = 0; im = cv2.cvtColor(imgs[k], cv2.COLOR_RGB2BGR); im = cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    for j, (u, v) in enumerate(uvs[k]):
        cv2.circle(im, (int(u * 4), int(v * 4)), 8, [(0, 255, 0), (255, 255, 0), (0, 128, 255), (255, 0, 255)][j], 2)
    cv2.imwrite(a.preview, im)
print('xong', a.out, len(imgs))
