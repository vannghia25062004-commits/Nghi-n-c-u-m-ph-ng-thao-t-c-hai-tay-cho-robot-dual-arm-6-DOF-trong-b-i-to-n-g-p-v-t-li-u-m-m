"""PHAN 3 - Quy trinh gap vai bang hai tay UR5e trong mo phong vat ly MuJoCo.

Mot lan gap doi = [tiep can -> ha xuong -> khep (nam) -> nang -> keo/mang sang canh doi dien -> ha -> mo (tha) -> rut len].
Hai tay nam hai goc gan robot cua mep gan, mang chung sang hai goc doi dien (gap doi theo truc u). n_folds = 2 la gap tu.
Diem nam duoc XAC DINH TU TRANG THAI VAI: moi lan gap, cac dinh vai duoc doc ra, khung chu nhat nho nhat bao quanh vai
cho ra goc, huong gap u va do cao lop vai tren cung -> tu dieu chinh theo vi tri/goc xoay/so lop cua vai.

Cach chay:
  python fold_task.py                                  (mo viewer, 1 lan gap doi)
  python fold_task.py --folds 2 --yaw 8 --dx 0.01 --dy -0.02 --speed 1.2 --no-view
  python fold_task.py --help"""
import os, sys, time, json, argparse
from dataclasses import dataclass, asdict
import numpy as np
import mujoco
from ur_kin import URKin, SIDES, JOINT_ORDER, NJ, SEED, in_family, sample_seed, exp_rot, log_rot
from dualarm import DualArmSafety

DT = 0.02                       # luoi thoi gian cua ke hoach (s)
G_OPEN, G_CLOSE = 0.025, 0.0    # vi tri 2 ngon gripper: mo (50 mm tong), khep
HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class TaskParams:
    # --- trang thai ban dau cua vai
    cloth_x: float = 0.38           # tam vai, x (m) so voi goc robot
    cloth_y: float = 0.0
    cloth_yaw_deg: float = 0.0      # goc xoay quanh truc z
    cloth_side: float = 0.30
    cells: int = 8                  # luoi cells x cells o -> (cells+1)^2 dinh
    areal_mass: float = 3.2         # kg/m^2 (0.288 kg cho 30x30 cm)
    bend_len: float = 0.05          # chieu dai uon c (m) -> do cung uon B = rho*g*c^3
    thickness: float = 0.005
    # --- thao tac
    n_folds: int = 1                # (procedure='half') so lan gap doi lien tiep cung truc
    procedure: str = 'half'         # 'half' = 1 lan gap doi; 'square' = gap doi theo mot canh roi gap doi theo canh con lai (30x30 -> 15x15);
                                    # 'square4' = 'square' hai lan (30x30 -> 7.5x7.5)
    tilt2_deg: float = 20.0         # procedure='quarter': nghieng gripper (do) o lan gap 2 (tang kha nang voi cheo than)
    axis2_deg: float = -90.0        # procedure='quarter': huong gap cua lan 2 (deg, -90: keo tu +y sang -y; +90: nguoc lai)
    speed_scale: float = 1.0        # >1: nhanh hon
    z_carry: float = 0.22           # do cao TCP khi nang/mang (m)
    z_arc_max: float = 0.075        # do cao toi da cua cung mang mep (m) so voi diem nam
    z_arc_fwd: float = 0.15         # do cao toi da cua cung khi gap doi (m): ban kinh L/2 = 15 cm -> cung nua duong tron
    fwd_arc: bool = True            # gap doi: mep di theo cung tron quanh nep gap (nang + tien dong thoi) thay vi nang thang len roi mang ngang -> khong keo non vai truot ve phia robot
    hold_body: bool = True          # tay con lai ghim than vai (nam giu) khi tay kia gap canh
    hold_body_r: bool = False       # tay trai ghim than vai khi tay PHAI gap canh phai: mac dinh tat (ghim -> hai tay cham nhau trong mo hinh capsule o buoc lui, khoang cach -16 mm)
    pinch_fwd: bool = True          # gap doi: cung nam theo 'ham kep' (hang dinh sat mep) thay vi o 2x2 dinh
    grip_k_fwd: int = 3             # so dinh nam moi tay khi gap doi (ham kep)
    pinch_w: float = 0.012          # be rong 'ham kep' (m) doc huong keo: chi nhung dinh trong ham moi bi nam (buoc gap cua)
    hold_du: float = -0.07           # lech vi tri ghim doc u (m)
    hold_frac: float = 0.9          # vi tri ghim: ti le tu duong giua den mep phia tay giu
    fold_allow: float = 0.0         # bu nep gap (m): vai cung + luoi 3.75 cm khong gap sat duoc, nep gap 'cuon' mat ~3 cm vai -> mep canh dat truoc duong giua mot doan nay
    grip_k_side: int = 6            # so dinh vai duoc 'nam' (rang buoc) moi tay trong buoc gap cua
    z_carry_side: float = 0.09      # do cao TCP khi mang mep trong buoc gap cua (m): thap, de chi nang canh (canh dai W/2 = 15 cm), khong nhac ca manh vai
    tilt_far_deg: float = 0.0       # nghieng gripper ve phia truoc khi lam viec o xa (co tay lui ve phia robot -> tang tam voi)
    x_reach_max: float = 0.560      # x lon nhat TCP (huong xuong) voi toi duoc o do cao tha (m) - gioi han tam voi
    inset_a: float = 0.004          # TCP lui vao trong mep (m)
    inset_b: float = 0.012          # TCP lui vao trong ria (m)
    # --- an toan, danh gia, mo phong
    qd_max_deg: float = 90.0        # gioi han van toc khop (do/s) - GIA THIET, thay bang so lieu hang
    d_safe: float = 0.02            # khoang cach an toan giua hai tay (m)
    tol_mm: float = 40.0            # nguong dat: sai so goc so voi goc dich ly tuong (mm)
    z_low_margin: float = 0.008     # cho phep do cao tha cao hon muc ly tuong toi da (m); neu khong ha duoc thi rut ngan quang mang
    selfcollide: str = 'auto'
    dt_sim: float = 0.0004
    finger_collide: bool = False    # False: tat va cham ngon gripper-vai (nam gia lap bang rang buoc; va cham mesh-flex lam MuJoCo crash o buoc gap canh 2)
    flag: bool = True               # ve vai bang co to quoc (chi de nhin)


SCENE = """<mujoco model="ur_fold_task">
  <include file="{inc}"/>
  <option timestep="{dt}" integrator="Euler" gravity="0 0 -9.81"/>
  <statistic center="0.35 0 0.2" extent="1.0"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
{asset}  </asset>
  <worldbody>
    <light pos="0.5 0 2" dir="0 0 -1"/>
    <camera name="top" pos="0.40 0 1.15" xyaxes="0 -1 0 1 0 0"/>
    <camera name="view" pos="1.35 -0.9 0.75" xyaxes="0.55 0.83 0 -0.33 0.22 0.92"/>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 -0.75" rgba="0.9 0.9 0.9 1"/>
    <geom name="table" type="box" size="0.6 0.6 0.375" pos="0.4 0 -0.375" rgba="0.55 0.45 0.35 1" friction="0.8 0.005 0.0001"/>
    <flexcomp name="cloth" type="grid" dim="2" count="{n1} {n1} 1" spacing="{sp} {sp} {sp}" pos="{x} {y} 0.01"
              euler="0 0 {yaw}" mass="{mass}" radius="0.002" {mat}>
      <elasticity young="{E}" poisson="0" thickness="{h}" damping="0.01" elastic2d="both"/>
      <contact selfcollide="{sc}" internal="false" friction="1.0 0.005 0.0001"/>
    </flexcomp>
  </worldbody>
  <equality>
{eq}  </equality>
</mujoco>
"""


def write_scene(p: TaskParams, path):
    mass = p.areal_mass * p.cloth_side ** 2
    B = p.areal_mass * 9.81 * p.bend_len ** 3              # do cung uon tren don vi chieu rong (Peirce): B = w c^3
    E = 12 * B / p.thickness ** 3                          # mo-dun tuong duong: B = E h^3 / 12
    if p.flag and os.path.exists(os.path.join(HERE, 'flag.png')):
        asset = ('    <texture name="flag" type="2d" file="flag.png"/>\n'
                 '    <material name="flagmat" texture="flag" texuniform="false" specular="0"/>\n')
        mat = 'material="flagmat"'
    else:
        asset, mat = '', 'rgba="0.85 0.2 0.2 1"'
    eq = ''.join(f'    <connect name="grasp_{s}_{j}" body1="gripper_{s}_base" body2="cloth_0" anchor="0 0 0.13" active="false" solref="0.005 1"/>\n'
                 for s in SIDES for j in range(8))
    xml = SCENE.format(inc=os.environ.get('UR_DUAL', 'ur_dual.xml'), dt=p.dt_sim, asset=asset, n1=p.cells + 1, sp=p.cloth_side / p.cells, x=p.cloth_x, y=p.cloth_y,
                       yaw=np.radians(p.cloth_yaw_deg), mass=mass, mat=mat, E=E, h=p.thickness, sc=p.selfcollide, eq=eq)
    open(path, 'w', encoding='utf-8').write(xml)


def Rz(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def tool_R(theta, k, alpha):
    """Huong gripper: truc z cong cu huong xuong, quay yaw theta (+ k*180 do: gripper doi xung), nghieng ve phia +u mot goc alpha."""
    return Rz(theta) @ Ry(-alpha) @ Rz(k * np.pi) @ np.diag([1.0, -1.0, -1.0])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


NEAR_TILTS_DEG = (0.0, -10.0, 20.0)     # cac goc nghieng gripper (do) thu o buoc tiep can/nam/nang; 0 truoc, giu hanh vi cu


class PlanError(Exception):
    pass


class FoldTask:
    def __init__(self, p: TaskParams = None):
        self.p = p or TaskParams()
        path = os.path.join(HERE, f'_scene_{os.getpid()}.xml')
        write_scene(self.p, path)
        try:
            self.K = URKin(path)
        finally:
            os.remove(path)
        m = self.m = self.K.m
        self.d = mujoco.MjData(m)
        self.safe = DualArmSafety(self.K, qd_max=np.radians(self.p.qd_max_deg), d_safe=self.p.d_safe)
        # dieu khien vi tri + bu trong luc cho canh tay (UR5e that co bu trong luc trong bo dieu khien)
        for i in range(m.nu):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            kp, kv = (500.0, 5.0) if name.startswith('gripper') else (1500.0, 30.0)
            m.actuator_gainprm[i, 0] = kp
            m.actuator_biasprm[i, 1] = -kp
            m.actuator_biasprm[i, 2] = -kv
        if not self.p.finger_collide:
            for g in range(m.ngeom):
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] != 0:
                    m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
        for b in range(m.nbody):
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[b])) or '').startswith('ur_link_0_'):
                m.body_gravcomp[b] = 1.0
        J = mujoco.mjtObj.mjOBJ_JOINT
        A = mujoco.mjtObj.mjOBJ_ACTUATOR
        self.act = {s: [mujoco.mj_name2id(m, A, f'ur_joint_{j}_{s}') for j in JOINT_ORDER] for s in SIDES}
        self.gact = {s: [mujoco.mj_name2id(m, A, f'gripper_{s}_joint'), mujoco.mj_name2id(m, A, f'gripper_{s}_joint_m')] for s in SIDES}
        self.gadr = {s: [m.jnt_qposadr[mujoco.mj_name2id(m, J, n)] for n in (f'gripper_{s}_joint', f'gripper_{s}_joint_m')] for s in SIDES}
        self.gbody = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'gripper_{s}_base') for s in SIDES}
        self.eq = {s: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'grasp_{s}_{j}') for j in range(8)] for s in SIDES}
        self.vbody = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'cloth_{i}') for i in range(m.nflexvert)]
        self.t_global, self.cur_phase, self.fold_idx = 0.0, 'start', 0
        self.line_k_null = None
        self.side_center = None
        self.log = {k: [] for k in ('t', 'phase', 'fold', 'tcp_l', 'tcp_r', 'ref_l', 'ref_r', 'clear', 'zmax')}
        self.reset()

    # ------------------------------------------------------------------ trang thai vai
    def verts(self):
        return self.d.flexvert_xpos.reshape(-1, 3).copy()

    def cloth_frame(self, v=None):
        """Khung chu nhat nho nhat bao quanh vai (xet goc -45..45 do): huong gap u (gan +x nhat), phap n, cac cuc tri a, b."""
        v = self.verts() if v is None else v
        xy = v[:, :2]
        best = None
        ax = getattr(self, 'axis_deg', 0.0)
        for th in np.radians(np.arange(ax - 45, ax + 45.01, 0.5)):
            u = np.array([np.cos(th), np.sin(th)])
            n = np.array([-np.sin(th), np.cos(th)])
            a, b = xy @ u, xy @ n
            area = (a.max() - a.min()) * (b.max() - b.min())
            if best is None or area < best[0] - 1e-12:
                best = (area, th, u, n, a.min(), a.max(), b.min(), b.max())
        _, th, u, n, a0, a1, b0, b1 = best
        # cac cuc tri a tinh RIENG cho cac dinh nam sat hai ria (goc vai): mep giua co the cong/vuot ra ngoai, goc thi khong
        a, b = xy @ u, xy @ n
        rim = np.minimum(np.abs(b - b0), np.abs(b - b1)) < 0.025
        return dict(theta=th, u=u, n=n, a0=a[rim].min(), a1=a[rim].max(), b0=b0, b1=b1, b0_all=b0, b1_all=b1,
                    a0_all=a0, a1_all=a1)

    def top_z(self, xy, v, radius=0.04):
        near = np.linalg.norm(v[:, :2] - xy, axis=1) < radius
        return v[near, 2].max() if near.any() else 0.0

    # ------------------------------------------------------------------ muc tieu nam/dich tu trang thai vai
    def _margin(self, s, q):
        """Khoang cach nho nhat tu q den gioi han khop (rad) - cang lon cang xa gioi han."""
        return float(np.min(np.minimum(q - self.K.lo[s], self.K.hi[s] - q)))

    def _release_ok(self, s, R, xyt, z):
        """TCP (huong R) co ha thang tu do cao mang xuong do cao z tai xyt duoc khong."""
        q0, ok, *_ = self.K.ik_multi(s, np.array([xyt[0], xyt[1], self.p.z_carry]), R,
                                     getattr(self, 'q_home', {}).get(s, SEED.copy()), n_restart=10)
        return ok and self._seg_path(s, q0, np.array([xyt[0], xyt[1], z]), R, 1.0) is not None

    def _targets(self, v, fr):
        p = self.p
        u, n = fr['u'], fr['n']
        L = fr['a1'] - fr['a0']
        corner = {'l': fr['b1'], 'r': fr['b0']}
        sgn = {'l': -1.0, 'r': 1.0}
        xy0 = {s: u * (fr['a0'] + p.inset_a) + n * (corner[s] + sgn[s] * p.inset_b) for s in SIDES}
        # quang duong mang toi da L (dua goc gan trung goc xa), khong vuot gioi han tam voi x_reach_max
        L_eff = min([L] + [(p.x_reach_max - xy0[s][0]) / max(u[0], 1e-6) for s in SIDES])
        Rfar = tool_R(fr['theta'], 0, np.radians(p.tilt_far_deg)); Rfar1 = tool_R(fr['theta'], 1, np.radians(p.tilt_far_deg))
        z_low = {s: self.top_z(xy0[s] + u * L_eff, v) + 0.018 + p.z_low_margin for s in SIDES}
        z_ok = z_low if self._legacy else {s: self._zmax - 0.01 for s in SIDES}       # che do moi: chi can ha duoc toi do cao tha toi da, khong rut ngan
        Rset = (Rfar, Rfar1) if len(self._allowk) == 2 else (Rfar,)
        def feasible(Lc):      # ca hai tay ha duoc xuong do cao tha tai quang duong Lc (khong rut ngan neu chi can tha cao hon)
            return all(any(self._release_ok(s, R_, xy0[s] + u * Lc, z_ok[s]) for R_ in Rset) for s in SIDES)   # gripper doi xung 180 do: thu ca 2 huong
        L_eff -= getattr(self, '_short', 0.0)       # rut ngan them (thu khi ke hoach day du bi va cham giua hai tay)
        if not feasible(L_eff):                      # khong ha thap duoc -> rut ngan quang mang (chia doi), toi da 6 cm
            lo, hi = max(L_eff - 0.06, 0.05), L_eff
            if feasible(lo):
                for _ in range(4):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
                L_eff = lo
            else:
                L_eff = lo
        T = {}
        for s in SIDES:
            xy = xy0[s]
            xyt = xy + u * L_eff
            zg = self.top_z(xy, v) + 0.008                       # dau ngon cham dinh lop vai tren cung
            zr = self.top_z(xyt, v) + 0.018
            T[s] = dict(xy=xy, xyt=xyt, zg=zg, zr=zr, corner_b=corner[s], L_eff=L_eff)
        return T

    def _targets_side(self, v, fr, s):
        """Gap cua (gate fold) theo canh con lai: moi tay nam GIUA mep cua canh phia minh (tay trai: mep +n, tay phai: mep -n) va keo
        mep vao duong giua vai (quang duong W/2) -> chieu rong W giam mot nua. Moi tay chi lam viec o nua ban cua chinh no (tam voi mot ben)."""
        p = self.p
        u, n = fr['u'], fr['n']
        edge = fr['b1'] if s == 'l' else fr['b0']
        sg = -1.0 if s == 'l' else 1.0                      # huong keo (vao giua) doc n
        am = 0.5 * (fr['a0_all'] + fr['a1_all'])
        if s == 'l' or self.side_center is None:            # duong giua = giua be rong vai TRUOC khi gap canh; canh thu hai dung lai cung duong nay
            self.side_center = 0.5 * (fr['b0'] + fr['b1']) * n + u * am
        bc = float(self.side_center @ n)
        W = 2 * abs(edge - bc)
        xy = u * am + n * (edge + sg * p.inset_a)
        xyt = xy + sg * n * (W / 2 - p.fold_allow)
        zg = self.top_z(xy, v) + 0.008
        zr = self.top_z(xyt, v) + 0.018
        return dict(xy=xy, xyt=xyt, zg=zg, zr=zr, corner_b=edge, L_eff=W / 2 - p.fold_allow, sg=sg)

    def _arc(self, T, zg, zr, zmax=None):
        """4 diem tren cung tron (nua duong tron) quanh nep gap: ban kinh r = W/4 (canh gap dai W/4), cao toi da zg + r_z."""
        n_hat = (T['xyt'] - T['xy']) / np.linalg.norm(T['xyt'] - T['xy'])
        L = np.linalg.norm(T['xyt'] - T['xy'])
        r = L / 2
        out = []
        for ph in np.radians([35.0, 75.0, 115.0, 155.0]):
            xy = T['xy'] + n_hat * r * (1 - np.cos(ph))
            z = zg + min(r, self.p.z_arc_max if zmax is None else zmax) * np.sin(ph)
            out.append(np.array([xy[0], xy[1], max(z, zr + 0.01 if ph > np.pi / 2 else z)]))
        return out

    def _seed_pool(self, s):
        """Vai cau hinh khoi tao 'tot' cho tay s: nghiem IK cua tu the nam danh nghia (vai khong xoay) - dung lam diem khoi dau
        cho cac tu the vai xoay nhe, ma IK khoi tao ngau nhien hay khong tim ra do sat bien tam voi."""
        if not hasattr(self, '_pool'):
            self._pool = {}
        if s not in self._pool:
            p = self.p
            sg = 1.0 if s == 'l' else -1.0
            pt = np.array([p.cloth_x - p.cloth_side / 2 + 0.01, sg * (p.cloth_side / 2 - 0.012), p.z_carry])
            rng, out = np.random.default_rng(7), []
            for k in (0, 1):
                for _ in range(40):
                    q0 = sample_seed(rng)
                    q, ok, *_ = self.K.ik(s, pt, tool_R(0.0, k, 0.0), q0, q_ref=SEED.copy(), max_iter=300)
                    if ok and in_family(q) and all(np.linalg.norm(q - o) > 0.3 for o in out):
                        out.append(q)
                    if len(out) >= 6 * (k + 1):
                        break
            self._pool[s] = out
        return self._pool[s]

    def _ik_candidates(self, s, pt, R, q_seed, n=3):
        """Cac nghiem IK khac nhau (cach nhau > 0.3 rad) tai diem pt: nghiem cuc bo tu q_seed truoc, roi cac khoi tao ngau nhien."""
        K, rng, out = self.K, np.random.default_rng(getattr(self, 'seed', 1)), []
        q, ok, *_ = K.ik(s, pt, R, q_seed, q_ref=q_seed, max_iter=300)
        if ok and in_family(q) and getattr(self, 'seed', 1) == 1:
            out.append(q)
        pool = list(self._seed_pool(s))
        for it in range(40 + len(pool)):
            if len(out) >= n:
                break
            q0 = pool[it] if it < len(pool) else sample_seed(rng)
            q, ok, *_ = K.ik(s, pt, R, q0, q_ref=q_seed, max_iter=300)
            if ok and in_family(q) and all(np.linalg.norm(q - o) > 0.3 for o in out):
                out.append(q)
        return out

    _allowk = (0, 1)    # chieu gripper duoc phep (gripper doi xung 180 do)
    _zmax = 0.10        # do cao tha toi da cho phep (m)
    _legacy = False     # True: cach cu (z tha thap + rut ngan quang duong toi da 6 cm)
    PREFER = None      # {'l': q, 'r': q}: neu dat, chon tu the san sang GAN cau hinh nay nhat trong cac phuong an kha thi (vd. tu the cho co dinh trong co-sim)

    def _choose_R(self, s, q_seed, pts, theta, all_opts=False, prefer=None):
        """Chon huong gripper va cau hinh khoi dau. Gripper doi xung qua 180 do quanh truc cong cu -> yaw = theta hoac theta+pi
        deu nam duoc vai. Voi tung (yaw, nghiem IK khoi dau), thu di het CHUOI doan thang (tren diem nam -> nam -> nang -> mang -> ha);
        hai doan cuoi dung huong nghieng ve phia truoc (tilt_far_deg, mac dinh 0). Chon phuong an di tron chuoi va xa gioi han khop
        nhat (diem so = khoang cach nho nhat toi gioi han khop); dung som neu diem so >= 0.10 rad.
        Tra ve ({'near': R, 'far': R}, diem so (<0 neu that bai), q khoi dau)."""
        K, best = self.K, None
        alpha = np.radians(self.p.tilt_far_deg)
        self._dbg = []
        self._opts_all = []
        for an_deg in NEAR_TILTS_DEG:
            # Goc nghieng 'gan' (o tren diem nam / nam / nang): 0 = thang dung nhu cu. Chi thu goc khac khi goc truoc khong ra phuong an
            # nao hoac phuong an qua sat gioi han khop (< 0.03 rad): mot so diem nam gan chan robot khong ha thang duoc khi gripper thang dung.
            if best is not None and best[1] >= 0.03:
                break
            an = np.radians(an_deg)
            for k in self._allowk:
                Rn, Rf = tool_R(theta, k, an), tool_R(theta, k, alpha)
                cands = self._ik_candidates(s, pts[0], Rn, q_seed)
                if not cands:
                    self._dbg.append((k, 'IK diem dau that bai'))
                for q_start in cands:
                    q, ok, mm = q_start, True, self._margin(s, q_start)
                    for ip, pt in enumerate(pts[1:], 1):
                        R = Rf if ip >= 3 else Rn
                        Qs = self._seg_path(s, q, pt, R, 2.0)
                        if Qs is None:
                            ok = False
                            self._dbg.append((k, f'doan {ip} that bai'))
                            break
                        mm = min(mm, min(self._margin(s, qq) for qq in Qs))
                        q = Qs[-1]
                    if ok:
                        self._opts_all.append((mm, dict(near=Rn, far=Rf), q_start))
                    if ok and (best is None or mm > best[1]):
                        best = (dict(near=Rn, far=Rf), mm, q_start)
                    if best is not None and best[1] >= 0.10 and not all_opts and prefer is None:
                        return best
        if best is None:
            return dict(near=tool_R(theta, 0, 0.0), far=tool_R(theta, 0, alpha)), -9.0, None
        if prefer is not None:                     # trong cac phuong an chay tron va du xa gioi han khop (>= 0.05 rad), lay cai GAN 'prefer' nhat (it phai xoay co tay khi chuyen tu tu the cho)
            ok_ = [o for o in self._opts_all if o[0] >= 0.05]
            if ok_:
                o = min(ok_, key=lambda o: np.linalg.norm(o[2] - prefer))
                return o[1], o[0], o[2]
        return best

    # ------------------------------------------------------------------ khoi tao
    def reset(self):
        d, m, K = self.d, self.m, self.K
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        v = self.verts()
        fr = self.cloth_frame(v)
        T = self._targets(v, fr)
        self.q_cur = {}
        cand = {}
        for s in SIDES:
            xy, xyt = T[s]['xy'], T[s]['xyt']
            pts = [np.array([xy[0], xy[1], self.p.z_carry]), np.array([xy[0], xy[1], T[s]['zg']]),
                   np.array([xy[0], xy[1], self.p.z_carry]), np.array([xyt[0], xyt[1], self.p.z_carry]),
                   np.array([xyt[0], xyt[1], T[s]['zr']])]
            Rd, score, q_start = self._choose_R(s, (self.PREFER or {}).get(s, SEED.copy()), pts, fr['theta'], prefer=(self.PREFER or {}).get(s))
            if score < 0:
                raise PlanError(f'IK that bai o tu the san sang ({s}): vai ngoai tam voi cua robot {self._dbg} theta={fr["theta"]:.3f}')
            self.q_cur[s] = q_start
            cand[s] = (score, q_start, pts)
        # Tu the san sang cua hai tay chon DOC LAP co the roi vao nhanh 'khuyu tay vat sang ben kia' (hai tay cham nhau ngay luc dau, vd vai lech
        # dy am lon): neu cap mac dinh khong du khoang cach an toan, tim cap (tay trai, tay phai) trong cac phuong an da co sao cho xa nhau nhat.
        if min(self.safe.clearance({'l': self.q_cur['l'], 'r': self.q_cur['r']})[0], 9.0) < self.p.d_safe + 0.02:
            allo = {}
            for s in SIDES:                              # chay lai KHONG dung som de lay het cac phuong an kha thi cua tung tay
                self._choose_R(s, SEED.copy(), cand[s][2], fr['theta'], all_opts=True)
                allo[s] = [(cand[s][0], cand[s][1])] + [(m_, q_) for m_, _, q_ in self._opts_all]
            ol, orr = allo['l'], allo['r']
            bestp = None
            for ml, ql in ol:
                for mr, qr in orr:
                    c = self.safe.clearance({'l': ql, 'r': qr})[0]
                    sc = min(c - self.p.d_safe, 0.5 * ml + 0.05, 0.5 * mr + 0.05)       # uu tien khong cham, roi moi toi bien khop
                    if bestp is None or sc > bestp[0]:
                        bestp = (sc, ql, qr)
            if bestp is not None:
                self.q_cur = {'l': bestp[1], 'r': bestp[2]}
        self.q_home = {s: self.q_cur[s].copy() for s in SIDES}     # nhanh tu the 'tot' (xa gioi han khop) de bam theo
        for s in SIDES:
            d.qpos[K.qadr[s]] = self.q_cur[s]
            d.ctrl[self.act[s]] = self.q_cur[s]
            d.ctrl[self.gact[s]] = G_OPEN
            for a in self.gadr[s]:
                d.qpos[a] = G_OPEN
        mujoco.mj_forward(m, d)
        for _ in range(int(0.4 / m.opt.timestep)):          # cho vai nam yen tren ban
            mujoco.mj_step(m, d)
        self.t_global = 0.0

    # ------------------------------------------------------------------ ke hoach mot lan gap
    def _nearest_ik(self, s, p, R, q_prev, n_try=10, sigma=0.35):
        """IK cho tu the dich, uu tien nghiem GAN cau hinh truoc nhat: thu cuc bo tu q_prev, neu khong hoi tu thi thu them
        cac khoi tao nhieu quanh q_prev va lay nghiem hoi tu gan nhat."""
        K = self.K
        q, ok, *_ = K.ik(s, p, R, q_prev, q_ref=q_prev, max_iter=150)
        if ok:
            return q, True
        rng = np.random.default_rng(0)
        best = None
        for _ in range(n_try):
            q0 = np.clip(q_prev + rng.normal(0, sigma, NJ), K.lo[s], K.hi[s])
            qq, good, *_ = K.ik(s, p, R, q0, q_ref=q_prev, max_iter=150)
            if good and (best is None or np.linalg.norm(qq - q_prev) < np.linalg.norm(best - q_prev)):
                best = qq
        return (best, True) if best is not None else (q, False)

    def _seg_path(self, s, q0, target, R1, T, nwp=12):
        """Duong thang cua TCP tu cau hinh q0 den target (huong R1), thoi gian T. Cach 1: IK cuc bo lien tuc (cartesian_line).
        Cach 2 (du phong): IK 'gan nhat' tai nwp diem doc duong thang roi noi suy khop theo luat thoi gian bac 5.
        Tra ve mang (N, 7) hoac None neu khong lam duoc / TCP lech duong thang > 2 cm."""
        K = self.K
        p0, R0 = K.fk(s, q0)
        _, Qs, good = K.cartesian_line(s, p0, R0, target, R1, q0, T, DT, stop_on_fail=True)
        if good:
            return Qs
        w = log_rot(R1 @ R0.T)
        qs = [np.array(q0, float)]
        for si in np.linspace(0, 1, nwp + 1)[1:]:
            q, ok = self._nearest_ik(s, p0 + si * (target - p0), exp_rot(si * w) @ R0, qs[-1])
            if not ok or np.abs(q - qs[-1]).max() > 0.7:
                return None
            qs.append(q)
        qs = np.array(qs)
        n = int(round(T / DT))
        tau = np.linspace(0, 1, n + 1)
        idx = (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5) * nwp
        Qs = np.array([np.interp(idx, np.arange(nwp + 1), qs[:, j]) for j in range(NJ)]).T
        D = target - p0
        P = np.array([K.fk(s, q)[0] for q in Qs[::4]])
        t = np.clip((P - p0) @ D / (D @ D), 0, 1)
        if np.linalg.norm(P - (p0 + np.outer(t, D)), axis=1).max() > 0.02:
            return None
        return Qs

    def _line(self, q0s, targets, Rs, T, name='', act=SIDES):
        """Doan thang cua TCP, hai tay CHUNG thoi gian T (dong bo); keo dai T neu mot tay vuot gioi han van toc khop."""
        for _ in range(6):
            Q = {}
            for s in SIDES:
                if s not in act:
                    Q[s] = np.tile(q0s[s], (int(round(T / DT)) + 1, 1))
                    continue
                Rt = Rs[s]['far'] if name in ('carry', 'carry2', 'carry3', 'lower', 'retreat') else Rs[s]['near']
                Qs = self._seg_path(s, q0s[s], targets[s], Rt, T)
                if Qs is None and name == 'retreat':
                    # sau khi tha, nang thang len z_carry co the vuot tam voi o xa: thu nang thap hon (mot phan quang duong) truoc khi bao loi
                    p0 = self.K.fk(s, q0s[s])[0]
                    for f in (0.7, 0.5, 0.3, 0.15):
                        Qs = self._seg_path(s, q0s[s], p0 + f * (targets[s] - p0), Rt, T)
                        if Qs is not None:
                            break
                if Qs is None:
                    raise PlanError(f'IK duong thang that bai o doan "{name}" ({s}): diem dich ngoai tam voi hoac gan ky di')
                Q[s] = Qs
            sc = self.safe.vel_scale(Q, DT)
            if sc <= 1.0001:
                return Q
            T = T * sc * 1.02
        return Q

    def _release_z(self, s, R, xyt, zr0):
        """Do cao tha thap nhat >= zr0 ma TCP ha thang xuong duoc tu do cao mang (gioi han tam voi)."""
        q0, ok, *_ = self.K.ik_multi(s, np.array([xyt[0], xyt[1], self.p.z_carry]), R, self.q_home[s])
        if not ok:
            raise PlanError(f'IK that bai tai diem mang ({s})')
        for z in np.arange(zr0, self._zmax, 0.006):
            if self._seg_path(s, q0, np.array([xyt[0], xyt[1], z]), R, 1.0) is not None:
                return float(z)
        raise PlanError(f'khong ha duoc xuong gan mat vai tai diem tha ({s}): ngoai tam voi')

    def _joint(self, q0s, q1s, T, name=''):
        for _ in range(6):
            Q = {s: self.K.quintic(q0s[s], q1s[s], T, DT)[1] for s in SIDES}
            sc = self.safe.vel_scale(Q, DT)
            if sc <= 1.0001:
                return Q
            T = T * sc * 1.02
        return Q

    def plan_fold(self, kind='fwd', arm=None):
        """Thu lan luot: (A) thả thấp, cả hai chiều gripper; (B) chỉ một chiều gripper nhưng thả cao tới 15 cm; (C) cách cũ (rút ngắn quãng gấp tới 6 cm)."""
        first = None
        for allowk, zmax, legacy in (((0, 1), 0.10, False), ((0,), 0.15, False), ((0, 1), 0.10, True)):
            self._allowk, self._zmax, self._legacy = allowk, zmax, legacy
            try:
                return self._plan_fold_seeds(kind, arm)
            except PlanError as e:
                if first is None: first = e
        self._allowk, self._zmax, self._legacy = (0, 1), 0.10, False
        raise first

    def _plan_fold_seeds(self, kind='fwd', arm=None):
        """Lap ke hoach. Neu cau hinh khoi dau chon tung tay rieng gay cham tay (hai tay cheo nhau), thu chon CAP cau hinh chung."""
        # Thu lan luot cac hat giong IK (self.seed) khac nhau: moi hat cho tap nghiem IK khoi dau khac nhau, nen mot so tu the vai
        # o ria vung (IK chon nghiem xep xi cham tay hoac gan ky di) se tim duoc cau hinh tot hon. Hat 1 la hanh vi cu.
        first = None
        for seed in (1, 2, 3):
            self.seed = seed
            try:
                return self._plan_fold(kind, arm)
            except PlanError as e:
                if first is None:
                    first = e
                    self.first_error = str(e)
                if kind != 'fwd':
                    continue
                self._forced = None
                try:
                    return self._plan_fold(kind, arm, pair=True, first_err=e)
                except PlanError:
                    pass
        self.seed = 1
        raise first

    def _pair_pick(self, TG, th, fr, n_cand=14, kind0='fwd'):
        """Chon cap (cau hinh khoi dau tay trai, tay phai) sao cho CA CHUOI doan thang cua hai tay deu kha thi, xa gioi han khop va hai tay
        khong cham nhau o moi moc cua chuoi (nam tren / nam / nang / mang / ha)."""
        p, K = self.p, self.K
        alpha = np.radians(p.tilt_far_deg)
        opts = {s: [] for s in SIDES}
        for s in SIDES:
            xy, xyt, zr = TG[s]['xy'], TG[s]['xyt'], TG[s]['zr']
            Rf0 = tool_R(th, 0, alpha)
            try:
                zr_s = self._release_z(s, Rf0, xyt, zr)
            except PlanError:
                continue
            if p.fwd_arc:
                pts = [np.array([xy[0], xy[1], p.z_carry]), np.array([xy[0], xy[1], TG[s]['zg']])] + self._arc(TG[s], TG[s]['zg'], zr_s, p.z_arc_fwd if kind0 == 'fwd' else None) + [np.array([xyt[0], xyt[1], zr_s])]
            else:
                pts = [np.array([xy[0], xy[1], p.z_carry]), np.array([xy[0], xy[1], TG[s]['zg']]), np.array([xy[0], xy[1], p.z_carry]),
                       np.array([xyt[0], xyt[1], p.z_carry]), np.array([xyt[0], xyt[1], zr_s])]
            for an_deg in NEAR_TILTS_DEG:             # goc nghieng gan: chi thu goc tiep theo khi tay nay chua co phuong an nao
                if opts[s]:
                    break
                an = np.radians(an_deg)
                for k in (0, 1):
                    Rn, Rf = tool_R(th, k, an), tool_R(th, k, alpha)
                    for q_start in self._ik_candidates(s, pts[0], Rn, self.q_home[s], n=n_cand):
                        q, ok, wps, mm = q_start, True, [q_start], self._margin(s, q_start)
                        for ip, pt in enumerate(pts[1:], 1):
                            Qs = self._seg_path(s, q, pt, Rf if ip >= 3 else Rn, 2.0)
                            if Qs is None:
                                ok = False
                                break
                            mm = min(mm, min(self._margin(s, qq) for qq in Qs))
                            q = Qs[-1]
                            wps.append(Qs[len(Qs) // 2]); wps.append(q)
                        if ok:
                            opts[s].append((mm, dict(near=Rn, far=Rf), q_start, wps, zr_s))
        if not opts['l'] or not opts['r']:
            return None
        best = None; allp = []
        for ol in opts['l']:
            for orr in opts['r']:
                c = min(self.safe.clearance({'l': a_, 'r': b_})[0] for a_, b_ in zip(ol[3], orr[3]))
                for f in np.linspace(0, 1, 9):                     # doan 'approach': noi suy khop tu cau hinh hien tai den cau hinh khoi dau
                    c = min(c, self.safe.clearance({'l': self.q_cur['l'] + f * (ol[2] - self.q_cur['l']),
                                                    'r': self.q_cur['r'] + f * (orr[2] - self.q_cur['r'])})[0])
                sc = min(c - p.d_safe, ol[0], orr[0])
                if best is None or sc > best[0]:
                    best = (sc, ol, orr)
                allp.append((sc, ol, orr))
        pf = self.PREFER
        if pf is not None:                                         # uu tien cap gan tu the cho nhat (robot ha thang xuong gap, khong xoay co tay/khuỷu lung tung)
            okp = [x for x in allp if x[0] >= 0.04]
            if okp:
                best = min(okp, key=lambda x: np.linalg.norm(x[1][2] - pf['l']) + np.linalg.norm(x[2][2] - pf['r']))
        return {'l': best[1], 'r': best[2]}

    def _plan_fold(self, kind='fwd', arm=None, pair=False, first_err=None):
        """kind='fwd': hai tay cung nam hai goc mep gan, mang sang mep xa (gap doi theo truc u).
        kind='side': chi tay `arm` hoat dong - nam giua mep canh phia minh va keo vao duong giua (gap cua), tay con lai dung yen."""
        p, K = self.p, self.K
        v = self.verts()
        fr = self.cloth_frame(v)
        u, n, th = fr['u'], fr['n'], fr['theta']
        act = list(SIDES) if kind == 'fwd' else [arm]
        zc = p.z_carry if kind == 'fwd' else p.z_carry_side
        L = fr['a1'] - fr['a0'] if kind == 'fwd' else (fr['b1'] - fr['b0']) / 2
        TG = self._targets(v, fr) if kind == 'fwd' else {arm: self._targets_side(v, fr, arm)}
        if kind == 'side':
            L = float(np.linalg.norm(TG[arm]['xyt'] - TG[arm]['xy']))
        grasp, carry_xy, info, Rs, q_starts, arcs = {}, {}, {}, {}, {}, {}
        forced = self._pair_pick(TG, th, fr) if pair else None
        if pair and forced is None:
            raise first_err
        for s in act:
            xy, xyt, zg, zr = TG[s]['xy'], TG[s]['xyt'], TG[s]['zg'], TG[s]['zr']
            grasp[s] = np.array([xy[0], xy[1], zg])
            carry_xy[s] = (xy, xyt, zr)
            best = None
            if forced:
                best = (1.0, forced[s][1], forced[s][2], forced[s][4])
                if kind == 'side' or p.fwd_arc:
                    arcs[s] = self._arc(TG[s], zg, forced[s][4], p.z_arc_fwd if kind == 'fwd' else None)
            for dth in (() if forced else ((0.0,) if kind == 'fwd' else (0.0, np.pi / 2))):
                zr_s = None
                for kk_ in ((0,) if self._legacy else self._allowk):   # gripper doi xung 180 do: lay do cao tha thap nhat cua hai chieu (mot chieu co the ha duoc thap hon)
                    try:
                        z_ = self._release_z(s, tool_R(th + dth, kk_, np.radians(p.tilt_far_deg)), xyt, zr)
                        zr_s = z_ if zr_s is None else min(zr_s, z_)
                    except PlanError:
                        pass
                if zr_s is None:
                    continue
                if kind == 'fwd' and not p.fwd_arc:
                    pts = [np.array([xy[0], xy[1], p.z_carry]), grasp[s], np.array([xy[0], xy[1], zc]),
                           np.array([xyt[0], xyt[1], zc]), np.array([xyt[0], xyt[1], zr_s])]
                else:
                    arcs[s] = self._arc(TG[s], zg, zr_s, p.z_arc_fwd if kind == 'fwd' else None)
                    pts = [np.array([xy[0], xy[1], p.z_carry]), grasp[s]] + arcs[s] + [np.array([xyt[0], xyt[1], zr_s])]
                R_, score, q_s = self._choose_R(s, self.q_home[s], pts, th + dth, prefer=(self.PREFER or {}).get(s))
                if self.PREFER and score >= 0.05 and q_s is not None:       # gripper khong can song song mep: chon goc lech (<= 30 do) cho tu the GAN the cho nhat
                    cost = float(np.linalg.norm(q_s - self.PREFER[s])) + 0.5 * abs(dth)
                    if best is None or best[0] < 0.05 or cost < best[4]:
                        best = (score, R_, q_s, zr_s, cost)
                    continue
                if score >= 0 and (best is None or (score > best[0] and not (self.PREFER and best[0] >= 0.05))):
                    best = (score, R_, q_s, zr_s, 1e9)
            if best is None:
                raise PlanError(f'IK that bai ({s}): diem nam/dich ngoai tam voi')
            _, Rs[s], q_starts[s], zr = best[:4]
            carry_xy[s] = (xy, xyt, zr)
            # dinh vai dich: dinh gan diem nam nhat (chon lop tren cung) va vi tri dich ly tuong cua no
            if kind == 'fwd':
                ab = np.stack([v[:, :2] @ u - fr['a0'], v[:, :2] @ n - TG[s]['corner_b']], axis=1)
                disp = u * L
            else:
                ab = np.stack([v[:, :2] @ u - 0.5 * (fr['a0_all'] + fr['a1_all']), v[:, :2] @ n - TG[s]['corner_b']], axis=1)
                disp = TG[s]['sg'] * n * L
            dist = np.linalg.norm(ab, axis=1)
            cand = np.where(dist < dist.min() + 0.006)[0]
            idx = cand[np.argmax(v[cand, 2])]
            info[s] = dict(idx=int(idx), target_xy=v[idx, :2] + disp, plan_xy=v[idx, :2] + (u * TG[s]['L_eff'] if kind == 'fwd' else disp))
        sp = max(p.speed_scale, 1e-3)
        hold = None                                  # tay giu: tay con lai ghim than vai (nam yen) trong luc tay hoat dong gap canh
        if kind == 'side' and p.hold_body and (arm == 'l' or p.hold_body_r):
            hold = 'r' if arm == 'l' else 'l'
            edge_h = fr['b0'] if hold == 'r' else fr['b1']
            bc = float(self.side_center @ n)
            am = 0.5 * (fr['a0_all'] + fr['a1_all'])
            xy_h = u * (am + p.hold_du) + n * (bc + p.hold_frac * (edge_h - bc))
            zh = self.top_z(xy_h, v) + 0.008
            grasp[hold] = np.array([xy_h[0], xy_h[1], zh])
            best = None
            for dth in (0.0, np.pi / 2):
                pts_h = [np.array([xy_h[0], xy_h[1], p.z_carry]), grasp[hold], np.array([xy_h[0], xy_h[1], p.z_carry])]
                R_, score, q_s = self._choose_R(hold, self.q_home[hold], pts_h, th + dth, prefer=(self.PREFER or {}).get(hold))
                if score >= 0 and (best is None or score > best[0]):
                    best = (score, R_, q_s)
            if best is None:
                raise PlanError(f'IK that bai (tay giu {hold}): diem ghim than vai ngoai tam voi')
            _, Rs[hold], q_starts[hold] = best
        mv = list(act) + ([hold] if hold else [])     # cac tay chuyen dong o buoc tiep can/ha/khep
        CL, OP = G_CLOSE, G_OPEN
        gc = {s: CL for s in mv}
        if kind == 'fwd' and not p.fwd_arc:
            move = [('lift', 'line', 2.0 / sp, act), ('carry', 'line', 3.0 / sp, act)]
        else:                                    # mep di theo cung tron quanh nep gap: 4 diem tren cung
            move = [('lift', 'line', 1.5 / sp, act), ('carry', 'line', 1.2 / sp, act),
                    ('carry2', 'line', 1.2 / sp, act), ('carry3', 'line', 1.2 / sp, act)]
        # moi buoc: (ten, loai, thoi gian, cac tay chuyen dong, vi tri dich cua gripper tung tay)
        steps = [('descend', 'line', 2.0 / sp, mv, {s: OP for s in mv}), ('close', 'hold', 1.0, mv, gc)]
        steps += [(nm, k, T, a, {}) for nm, k, T, a in move]
        steps += [('lower', 'line', 2.0 / sp, act, {}), ('open', 'hold', 1.0, act, {s: OP for s in act}),
                  ('retreat', 'line', 2.0 / sp, act, {})]
        if kind == 'side':                       # tay vua gap ve tu the cho (xa vung lam viec); roi tay giu nha than vai, nang len, ve cho
            steps.append(('park', 'joint', 3.0 / sp, list(act), {}))
        if hold:
            steps += [('open_h', 'hold', 1.0, [hold], {hold: OP}), ('lift_h', 'line', 1.5 / sp, [hold], {}),
                      ('park_h', 'joint', 3.0 / sp, [hold], {})]
        steps.append(('settle', 'hold', 2.0, [], {}))
        above = {s: np.array([grasp[s][0], grasp[s][1], p.z_carry]) for s in mv}
        far = max(np.linalg.norm(K.fk(s, self.q_cur[s])[0] - above[s]) for s in mv)
        # q_cur (tu the san sang do reset chon theo chuoi doan thang cu) co the o NHANH IK khac q_starts (chon theo chuoi cung): TCP trung nhau
        # nhung cau hinh khop khac (vd huong gripper lech 180 do) -> ha thang tu q_cur that bai. Khi do van chen buoc 'approach' trong khong gian khop.
        jd = max(float(np.abs(self.q_cur[s] - q_starts[s]).max()) for s in mv)
        if far > 0.005 or jd > 0.05:
            steps.insert(0, ('approach', 'joint', 3.0 / sp, mv, {}))
        tgt = {'approach': above,
               'descend': {s: grasp[s] for s in mv},
               'lift': {s: np.array([carry_xy[s][0][0], carry_xy[s][0][1], zc]) for s in act},
               'carry': {s: np.array([carry_xy[s][1][0], carry_xy[s][1][1], zc]) for s in act},
               'carry2': {}, 'carry3': {},
               'lower': {s: np.array([carry_xy[s][1][0], carry_xy[s][1][1], carry_xy[s][2]]) for s in act},
               'retreat': {s: np.array([carry_xy[s][1][0], carry_xy[s][1][1], p.z_carry]) for s in act},
               'lift_h': {s: above[s] for s in ([hold] if hold else [])}}
        if kind == 'side' or p.fwd_arc:
            for s in act:
                tgt['lift'][s], tgt['carry'][s] = arcs[s][0], arcs[s][1]
                tgt['carry2'][s], tgt['carry3'][s] = arcs[s][2], arcs[s][3]
        q_arm = {s: self.q_cur[s].copy() for s in SIDES}
        Q = {s: [q_arm[s].copy()] for s in SIDES}
        Gs = {s: [G_OPEN] for s in SIDES}
        phases, events = ['start'], {}
        for name, kindx, T, sact, gd in steps:
            if kindx == 'joint':                     # tiep can/ve cho trong khong gian khop, o do cao an toan
                src = self.q_home if name.startswith('park') else q_starts
                q1 = {s: (src[s] if s in sact else q_arm[s]) for s in SIDES}
                seg = self._joint(q_arm, q1, T, name)
                nseg = len(seg['l']) - 1
                zmin = min(K.fk(s, q)[0][2] for s in sact for q in seg[s][::5])
                if zmin < getattr(self.p, 'z_joint_min', 0.10):
                    raise PlanError(f'doan "{name}" ha qua thap (z = {zmin:.2f} m)')
            elif kindx == 'line':
                seg = self._line(q_arm, tgt[name], Rs, T, name, sact)
                nseg = len(seg['l']) - 1
            else:
                nseg = int(round(T / DT))
                seg = {s: np.tile(q_arm[s], (nseg + 1, 1)) for s in SIDES}
            for s in SIDES:
                Q[s] += list(seg[s][1:])
                q_arm[s] = seg[s][-1].copy()
                Gs[s] += list(np.linspace(Gs[s][-1], gd.get(s, Gs[s][-1]), nseg + 1)[1:])
            phases += [name] * nseg
            idx_end = len(phases) - 1
            if name == 'close':
                events.setdefault(idx_end, []).extend(('grasp', s) for s in mv)
            if name == 'lower':
                events.setdefault(idx_end, []).extend(('release', s) for s in act)
            if name == 'park' and hold:
                events.setdefault(idx_end, []).append(('release', hold))
        Q = {s: np.array(Q[s]) for s in SIDES}
        chk = self.safe.check_plan(Q, DT)
        if not (chk['limit_ok'] and chk['vel_ok'] and chk['collision_free']):
            worst = min(range(0, len(Q['l']), 5), key=lambda i: self.safe.clearance({s: Q[s][i] for s in SIDES})[0])
            if os.environ.get('FOLD_DUMP'): np.savez(os.environ['FOLD_DUMP'], Ql=Q['l'], Qr=Q['r'], worst=worst, phases=np.array(phases))
            raise PlanError(f'ke hoach vi pham rang buoc an toan (tai buoc "{phases[worst]}"): {chk}')
        L_eff = TG['l']['L_eff'] if kind == 'fwd' else L
        return dict(Q=Q, G={s: np.array(Gs[s]) for s in SIDES}, events=events, phases=phases, info=info, L=L, L_eff=L_eff, theta=th, check=chk,
                    carry_goal={s: tgt['carry'][s] for s in act}, v_pre=v, kind=kind, active=act, hold=hold,
                    pinch_axis={s: (TG[s]['xyt'] - TG[s]['xy']) / max(np.linalg.norm(TG[s]['xyt'] - TG[s]['xy']), 1e-9) for s in act})

    # ------------------------------------------------------------------ gap / tha
    def attach(self, side, k=4, axis=None):
        """'Nam' vai: rang buoc k dinh gan TCP nhat vao gripper. Neu cho `axis` (huong keo nam ngang): chi xet cac dinh nam trong 'ham kep'
        (|lech doc axis| < pinch_w), tuc hang dinh sat mep - ham kep ke mep vai chu khong ke ca hang dinh phia trong."""
        m, d = self.m, self.d
        tcp = d.site_xpos[self.K.site[side]]
        Rb, pb = d.xmat[self.gbody[side]].reshape(3, 3), d.xpos[self.gbody[side]]
        v = self.verts()
        dist = np.linalg.norm(v - tcp, axis=1)
        if axis is not None:
            off = np.abs((v[:, :2] - tcp[:2]) @ np.asarray(axis)[:2])
            dist = np.where(off < self.p.pinch_w, dist, 1e9)
        idx = np.argsort(dist)[:k]
        for e, vi in zip(self.eq[side], idx):
            m.eq_obj2id[e] = self.vbody[vi]
            m.eq_data[e, 0:3] = Rb.T @ (v[vi] - pb)
            m.eq_data[e, 3:6] = 0.0
            d.eq_active[e] = 1

    def release(self, side):
        for e in self.eq[side]:
            self.d.eq_active[e] = 0

    # ------------------------------------------------------------------ chay
    def _step_sample(self, plan, i):
        m, d = self.m, self.d
        n = int(round(DT / m.opt.timestep))
        Q, G = plan['Q'], plan['G']
        for k in range(n):
            f = k / n
            for s in SIDES:
                d.ctrl[self.act[s]] = Q[s][i] + f * (Q[s][i + 1] - Q[s][i])
                d.ctrl[self.gact[s]] = G[s][i] + f * (G[s][i + 1] - G[s][i])
            mujoco.mj_step(m, d)

    def run_plan(self, plan, callbacks=()):
        K = self.K
        ref = {s: np.array([K.fk(s, q)[0] for q in plan['Q'][s]]) for s in SIDES}
        N = len(plan['Q']['l'])
        for i in range(N - 1):
            for ev, s in plan['events'].get(i, []):
                if ev == 'grasp':
                    if s == plan.get('hold') or (plan['kind'] == 'fwd' and not self.p.pinch_fwd):
                        self.attach(s, 4)
                    elif plan['kind'] == 'fwd':
                        self.attach(s, self.p.grip_k_fwd, axis=plan['pinch_axis'][s])
                    else:
                        self.attach(s, self.p.grip_k_side, axis=plan['pinch_axis'][s])
                else:
                    self.release(s)
            self._step_sample(plan, i)
            self.t_global += DT
            self.cur_phase = plan['phases'][i + 1]
            L = self.log
            L['t'].append(self.t_global); L['phase'].append(self.cur_phase); L['fold'].append(self.fold_idx)
            L['tcp_l'].append(self.d.site_xpos[K.site['l']].copy()); L['tcp_r'].append(self.d.site_xpos[K.site['r']].copy())
            L['ref_l'].append(ref['l'][i + 1]); L['ref_r'].append(ref['r'][i + 1])
            if i % 5 == 0:
                qq = {s: self.d.qpos[K.qadr[s]].copy() for s in SIDES}
                L['clear'].append((self.t_global, self.safe.clearance(qq)[0]))
            L['zmax'].append(self.d.flexvert_xpos.reshape(-1, 3)[:, 2].max())
            for cb in callbacks:
                if cb(self, i) is False:
                    return False
        for s in SIDES:
            self.q_cur[s] = plan['Q'][s][-1].copy()
        return True

    # ------------------------------------------------------------------ danh gia mot lan gap
    def evaluate_fold(self, plan, t_start_idx):
        v1 = self.verts()
        out = {}
        errs = []
        for s in plan['active']:
            e = 1000 * np.linalg.norm(v1[plan['info'][s]['idx'], :2] - plan['info'][s]['target_xy'])
            out[f'err_{s}_mm'] = float(e)                      # so voi goc dich ly tuong (goc xa cua vai)
            out[f'err_plan_{s}_mm'] = float(1000 * np.linalg.norm(v1[plan['info'][s]['idx'], :2] - plan['info'][s]['plan_xy']))
            errs.append(e)
        out['shortfall_mm'] = float(1000 * (plan['L'] - plan['L_eff']))
        out['err_mean_mm'] = float(np.mean(errs))
        out['success'] = bool(max(errs) < self.p.tol_mm and not np.isnan(v1).any())
        # phoi hop hai tay trong doan 'carry'
        L = self.log
        ph = np.array(L['phase']); fo = np.array(L['fold'])
        sel = np.where((ph == 'carry') & (fo == self.fold_idx))[0]
        if len(sel) and len(plan['active']) == 2:
            tl, tr = np.array(L['tcp_l'])[sel], np.array(L['tcp_r'])[sel]
            rl, rr = np.array(L['ref_l'])[sel], np.array(L['ref_r'])[sel]
            d_act, d_ref = np.linalg.norm(tl - tr, axis=1), np.linalg.norm(rl - rr, axis=1)
            out['sep_err_mm'] = float(1000 * np.abs(d_act - d_ref).mean())
            out['track_rms_mm'] = float(1000 * np.sqrt(np.mean(np.r_[np.sum((tl - rl) ** 2, 1), np.sum((tr - rr) ** 2, 1)])))
            tt = np.array(L['t'])[sel]
            def t_reach(tcp, ref):
                D = ref[-1] - ref[0]                       # tien do doc quang duong keo: toi 95% thi coi nhu den noi
                prog = (tcp - ref[0]) @ D / (D @ D)
                hit = np.where(prog >= 0.95)[0]
                return tt[hit[0]] if len(hit) else np.nan
            out['sync_skew_s'] = float(abs(t_reach(tl, rl) - t_reach(tr, rr)))
        fsel = np.array([c[1] for c in L['clear'] if c[0] > t_start_idx])
        out['min_arm_clear_mm'] = float(1000 * fsel.min()) if len(fsel) else float('nan')
        out['plan_time_s'] = float((len(plan['Q']['l']) - 1) * DT)
        out['plan_max_qd_deg'] = float(np.degrees(plan['check']['max_qd']))
        return out

    def sequence(self):
        pr = self.p.procedure
        if pr == 'square':
            return [('fwd', None), ('side', 'l'), ('side', 'r')]
        if pr == 'sideL':                         # (chi de thu nghiem) mot canh gap cua tren vai phang
            return [('side', 'l')]
        if pr == 'quarter':                       # gap doi theo chieu canh (30x30 -> 30x15), roi gap doi tiep theo huong vuong goc bang hai tay (-> 15x15)
            self._axes = [0.0, self.p.axis2_deg]
            return [('fwd', None), ('fwd', None)]
        if pr == 'square4':
            return [('fwd', None), ('side', 'l'), ('side', 'r')] * 2
        return [('fwd', None)] * self.p.n_folds

    def cloth_size(self):
        """Kich thuoc hinh chu nhat nho nhat bao quanh vai (m): (doc u, doc n), tinh tren tat ca dinh."""
        fr = self.cloth_frame()
        return float(fr['a1_all'] - fr['a0_all']), float(fr['b1_all'] - fr['b0_all']) if 'b1_all' in fr else float(fr['b1'] - fr['b0'])

    def run_all(self, callbacks=(), verbose=True):
        """Thuc hien quy trinh gap (self.sequence()); tra ve dict ket qua."""
        seq = self.sequence()
        res = dict(params=asdict(self.p), folds=[], success=False, reason='', n_steps=len(seq))
        t0 = time.time()
        try:
            for k, (kind, arm) in enumerate(seq):
                self.fold_idx = k
                self.axis_deg = getattr(self, '_axes', [0.0] * len(seq))[k]
                if self.p.procedure == 'quarter':
                    self.p.tilt_far_deg = self.p.tilt2_deg if k > 0 else 0.0
                plan = self.plan_fold(kind, arm)
                t_start = self.t_global
                if verbose:
                    nm = 'gap doi (hai tay, mep gan -> mep xa)' if kind == 'fwd' else f'gap cua canh {"trai" if arm == "l" else "phai"} (tay {arm}, mep -> duong giua)'
                    print(f'--- Buoc {k + 1}/{len(seq)}: {nm}: quang duong {plan["L"]*100:.1f} cm (mang {plan["L_eff"]*100:.1f} cm), goc vai = {np.degrees(plan["theta"]):.1f} do, '
                          f'khoang cach hai tay >= {plan["check"]["min_arm_dist"]*1000:.0f} mm, ke hoach {len(plan["Q"]["l"])*DT:.0f} s', flush=True)
                if self.run_plan(plan, callbacks) is False:
                    res['reason'] = 'bi dung'
                    break
                m = self.evaluate_fold(plan, t_start)
                m['kind'], m['arm'] = kind, arm
                a, b = self.cloth_size()
                m['size_after_cm'] = [round(100 * a, 1), round(100 * b, 1)]
                vv = self.verts()
                m['aabb_cm'] = [round(100 * float(np.ptp(vv[:, 0])), 1), round(100 * float(np.ptp(vv[:, 1])), 1)]
                m['x_range_cm'] = [round(100 * float(vv[:, 0].min()), 1), round(100 * float(vv[:, 0].max()), 1)]
                m['y_range_cm'] = [round(100 * float(vv[:, 1].min()), 1), round(100 * float(vv[:, 1].max()), 1)]
                res['folds'].append(m)
                if verbose:
                    errs = ', '.join(f'{s}: {m[f"err_{s}_mm"]:.1f} mm' for s in plan['active'])
                    print(f'    sai so diem gap ({errs}) -> {"DAT" if m["success"] else "KHONG DAT"}; kich thuoc vai sau buoc: {m["size_after_cm"][0]} x {m["size_after_cm"][1]} cm; x {m["x_range_cm"]} y {m["y_range_cm"]}', flush=True)
            res['success'] = bool(res['folds']) and len(res['folds']) == len(seq) and all(f['success'] for f in res['folds'])
        except PlanError as e:
            res['reason'] = f'khong lap duoc ke hoach: {e}'
        res['final_size_cm'] = [round(100 * x, 1) for x in self.cloth_size()]
        res['wall_s'] = time.time() - t0
        res['sim_time_s'] = self.t_global
        return res


def parse():
    ap = argparse.ArgumentParser(description='Gap vai bang hai tay UR5e (MuJoCo)')
    ap.add_argument('--folds', type=int, default=1, help='so lan gap doi cung truc (procedure=half)')
    ap.add_argument('--procedure', default='half', choices=['half', 'square', 'square4', 'quarter'])
    ap.add_argument('--axis2', type=float, default=-90.0)
    ap.add_argument('--dx', type=float, default=0.0, help='dich tam vai theo x so voi mac dinh (m)')
    ap.add_argument('--dy', type=float, default=0.0)
    ap.add_argument('--yaw', type=float, default=0.0, help='goc xoay ban dau cua vai (do)')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--no-flag', action='store_true', help='vai mau do tron')
    ap.add_argument('--no-view', action='store_true')
    ap.add_argument('--json', default='', help='ghi ket qua ra file json')
    return ap.parse_args()


if __name__ == '__main__':
    a = parse()
    P = TaskParams(n_folds=a.folds, procedure=a.procedure, axis2_deg=a.axis2, cloth_yaw_deg=a.yaw, speed_scale=a.speed, flag=not a.no_flag)
    P.cloth_x += a.dx
    P.cloth_y += a.dy
    task = FoldTask(P)
    if a.no_view:
        res = task.run_all()
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(task.m, task.d) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            v.cam.fixedcamid = mujoco.mj_name2id(task.m, mujoco.mjtObj.mjOBJ_CAMERA, 'view')
            cb = lambda t, i: (v.sync(), v.is_running())[1] and None
            res = task.run_all(callbacks=[cb])
            print('Xong. Dong cua so viewer de thoat.')
            while v.is_running():
                time.sleep(0.1)
    print(json.dumps({k: res[k] for k in ('success', 'reason', 'wall_s', 'sim_time_s')}, ensure_ascii=False))
    if a.json:
        json.dump(res, open(a.json, 'w'), ensure_ascii=False, indent=1, default=float)
