"""Dung chung cho mang kieu BiFold: camera tren ban, dat vai theo tu the, nhan pick/place, doi pixel <-> toa do ban."""
import os, sys, numpy as np, mujoco, cv2
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..', 'rl_gapvai')); sys.path.insert(0, here)
import gapvai_core as G
from make_plan import grid_vertices

IMG_W, IMG_H = 160, 120            # kich thuoc anh dua vao mang (render 640x480 roi thu nho x4)
REN_W, REN_H = 640, 480
HALF = 0.15                        # nua canh vai (m)
Z_CLOTH = 0.002

HOME_XY = (0.30, 0.26); HOME_Z = 0.155        # tu the CHO co dinh: hai tay doi xung qua mat phang y=0, TCP o (x, +-y, z)


def nominal_home(P):
    """Tu the cho CO DINH (mac dinh cua hai tay UR5e): TCP doi xung o (x, +-y, z), huong gripper tu do. Cau hinh khop lay GAN tu the san sang
    cua planner (nhom 'khuyu tay len, co tay xuong'), de tu cho -> diem gap chi la mot chuyen dong nho. P = TaskParams (vi tri vai danh nghia)."""
    from scipy.optimize import least_squares
    from fold_task import FoldTask
    t = FoldTask(P); K = t.K; out = {}
    for s, y in (('l', HOME_XY[1]), ('r', -HOME_XY[1])):
        ref = t.q_cur[s].copy(); tgt = np.array([HOME_XY[0], y, HOME_Z])
        f = lambda q: np.r_[200.0 * (K.fk(s, q)[0] - tgt), 0.3 * (q - ref)]
        r = least_squares(f, ref, bounds=(K.lo[s] + 0.02, K.hi[s] - 0.02))
        q = r.x
        if np.linalg.norm(K.fk(s, q)[0] - tgt) > 2e-3: raise RuntimeError('tu the cho ' + s + ': khong dat duoc TCP')
        out[s] = q
    return out


def make_cam():
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = [G.BASE_X0 + 0.06, 0.0, 0.0]; c.distance = 1.05; c.azimuth = 180.0; c.elevation = -90.0
    return c

class Cam:
    """Camera + phep chieu 3D <-> pixel (diem giua 2 'mat' stereo cua MuJoCo, xem camera/README)."""
    def __init__(self, task):
        self.task = task; self.m = task.m
        self.rend = mujoco.Renderer(self.m, REN_H, REN_W)
        self.cam = make_cam()
        self.rend.update_scene(task.d, camera=self.cam)
        g0, g1 = self.rend.scene.camera[0], self.rend.scene.camera[1]
        self.pos = (np.array(g0.pos) + np.array(g1.pos)) / 2
        self.fwd = np.array(g0.forward); self.up = np.array(g0.up); self.right = np.cross(self.fwd, self.up)
        self.f = 0.5 * REN_H / np.tan(np.radians(self.m.vis.global_.fovy) / 2)
    def proj(self, P, small=True):
        P = np.atleast_2d(P) - self.pos
        z = P @ self.fwd; x = P @ self.right; y = P @ self.up
        uv = np.c_[REN_W / 2 + self.f * x / z, REN_H / 2 - self.f * y / z]
        return uv * (IMG_W / REN_W) if small else uv
    def pix2xy(self, uv, z=Z_CLOTH):
        """pixel (anh nho) -> (x, y) tren mat phang z. Camera nhin thang xuong nen la phep affine."""
        uv = np.atleast_2d(uv) / (IMG_W / REN_W)
        zc = np.dot(np.array([0, 0, z]) - self.pos, self.fwd)
        x = (uv[:, 0] - REN_W / 2) * zc / self.f; y = -(uv[:, 1] - REN_H / 2) * zc / self.f
        P3 = self.pos + np.outer(x, self.right) + np.outer(y, self.up) + zc * self.fwd
        return P3[:, :2]
    def render(self, cloth_rgb=None):
        self.rend.update_scene(self.task.d, camera=self.cam)
        img = self.rend.render()
        return cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)

def set_cloth(task, cx, cy, yaw_deg):
    """Dat tam vai (cx, cy, huong yaw) bang cach doi qpos cua 81 dinh (khong dung lai mo hinh). cx, cy: toa do the gioi (m)."""
    m, d = task.m, task.d
    V = grid_vertices(cx, cy, yaw_deg, z=Z_CLOTH)
    for i, b in enumerate(task.vbody):
        adr = m.jnt_qposadr[m.body_jntadr[b]]
        d.qpos[adr:adr + 3] = V[i] - m.body_pos[b]
        dv = m.jnt_dofadr[m.body_jntadr[b]]; d.qvel[dv:dv + 3] = 0
    mujoco.mj_forward(m, d)
    return V

def labels_world(cx, cy, yaw_deg, inset_a=None, inset_b=None):
    """Diem kep (pick) va diem tha (place) ly tuong cua hai tay cho vai tai (cx, cy, yaw), giong fold_task._targets (khong gioi han tam voi).
       Tra ve dict: pick_l, pick_r, place_l, place_r (x, y) va (u, n)."""
    ia = G.RLMEAN['inset_a'] if inset_a is None else inset_a
    ib = G.RLMEAN['inset_b'] if inset_b is None else inset_b
    th = np.radians(yaw_deg); u = np.array([np.cos(th), np.sin(th)]); n = np.array([-np.sin(th), np.cos(th)])
    c = np.array([cx, cy]); a0 = c @ u - HALF; b0 = c @ n - HALF; b1 = c @ n + HALF
    pl = u * (a0 + ia) + n * (b1 - ib); pr = u * (a0 + ia) + n * (b0 + ib)
    L = 2 * HALF
    return dict(pick_l=pl, pick_r=pr, place_l=pl + u * L, place_r=pr + u * L, u=u, n=n)

def pose_from_picks(pl, pr, plc=None, prc=None, inset_a=None, inset_b=None):
    """Tu 2 diem kep (va 2 diem tha neu co) suy ra (cx, cy, yaw_deg) cua vai: nguoc cua labels_world."""
    ia = G.RLMEAN['inset_a'] if inset_a is None else inset_a
    d = pl - pr
    th = np.arctan2(-d[0], d[1])                       # n = (-sin, cos) // (pl - pr)
    if plc is not None:                                # dung them huong keo pick -> place
        dirs = [plc - pl, prc - pr]
        th2 = np.mean([np.arctan2(v[1], v[0]) for v in dirs])
        th = 0.5 * th + 0.5 * th2 if abs(th - th2) < np.radians(20) else th
    u = np.array([np.cos(th), np.sin(th)])
    c = 0.5 * (pl + pr) + u * (HALF - ia)
    return float(c[0]), float(c[1]), float(np.degrees(th))

def heat_target(uv, sigma=2.0):
    ys, xs = np.mgrid[0:IMG_H, 0:IMG_W]
    h = np.exp(-((xs - uv[0]) ** 2 + (ys - uv[1]) ** 2) / (2 * sigma ** 2))
    return (h / h.sum()).astype(np.float32)

# ---- cau lenh tieng Anh cho BiFold co ngon ngu (huong gap THAT trong anh, pick -> place)
PHRASE = {'up': ['fold the cloth in half from the bottom edge to the top edge', 'bring the bottom edge up to the top edge', 'fold the bottom half of the cloth up over the top half', 'fold the cloth upwards'],
          'down': ['fold the cloth in half from the top edge to the bottom edge', 'bring the top edge down to the bottom edge', 'fold the top half of the cloth down over the bottom half', 'fold the cloth downwards'],
          'right': ['fold the cloth in half from the left edge to the right edge', 'bring the left edge over to the right edge', 'fold the left half of the cloth over the right half', 'fold the cloth to the right'],
          'left': ['fold the cloth in half from the right edge to the left edge', 'bring the right edge over to the left edge', 'fold the right half of the cloth over the left half', 'fold the cloth to the left']}
def phrase_from_uv(uv, variant=0):
    """Cau lenh theo huong gap that trong anh (pick -> place); variant chon 1 trong 4 cach noi."""
    d = 0.5 * ((uv[2] - uv[0]) + (uv[3] - uv[1]))
    key = ('right' if d[0] > 0 else 'left') if abs(d[0]) > abs(d[1]) else ('down' if d[1] > 0 else 'up')
    return PHRASE[key][variant % len(PHRASE[key])]

