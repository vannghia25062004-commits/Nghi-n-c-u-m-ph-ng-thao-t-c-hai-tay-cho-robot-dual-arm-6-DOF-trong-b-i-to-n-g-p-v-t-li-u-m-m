"""PHAN 1: dong hoc thuan, dong hoc nghich, quy dao cho hai tay Universal Robots UR5e (MuJoCo + numpy).
Moi tay 6 khop quay (shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3), khong du thua.
TCP (tcp_l, tcp_r) = diem giua dau 2 ngon gripper, truc z cua TCP huong ra phia truoc gripper."""
import os
import numpy as np
import mujoco

SIDES = ('l', 'r')
JOINT_ORDER = ('1', '2', '3', '4', '5', '6')
NJ = len(JOINT_ORDER)

# UR5e co nhieu nghiem IK (toi da 8) cho cung mot tu the TCP. De tay chay on dinh, chi dung HO CAU HINH 'khuyu tay len, co tay xuong'
# (shoulder_lift < 0, elbow > 0, wrist_1 < 0, wrist_2 ~ -90 do khi gripper huong xuong); khop dau (pan) va khop cuoi (wrist_3) tu do.
# Hai ho cau hinh "khuyu len - co tay xuong": 'A' (wrist_2 am) va 'B' (co tay lat: q4+pi, -q5, q6+pi) - hai ho nay doi phia lech cua co tay so voi than tay
FAMILY = os.environ.get('UR_FAMILY', 'A')
if FAMILY == 'A':
    SEED = np.array([0.0, -1.6, 1.8, -1.8, -1.57, 0.0])               # cau hinh tham chieu
    FAM_LO = np.array([-9.0, -2.7, 0.2, -3.0, -2.3, -9.0]); FAM_HI = np.array([9.0, -0.5, 2.95, -0.3, -0.85, 9.0])
else:
    SEED = np.array([0.0, -1.6, 1.8, 1.34, 1.57, 0.0])
    FAM_LO = np.array([-9.0, -2.7, 0.2, 0.3, 0.85, -9.0]); FAM_HI = np.array([9.0, -0.5, 2.95, 3.0, 2.3, 9.0])
SEED_BOX = np.array([2.2, 0.6, 0.7, 0.7, 0.3, 3.0])               # do lech khi lay khoi tao ngau nhien quanh SEED


def in_family(q):
    q = np.asarray(q, float)
    return bool(np.all(q >= FAM_LO) and np.all(q <= FAM_HI))


def sample_seed(rng):
    return SEED + rng.uniform(-1, 1, NJ) * SEED_BOX


# ---------------------------------------------------------------- tien ich quay
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def exp_rot(w):
    """Vector quay w (rad) -> ma tran quay (cong thuc Rodrigues)."""
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_rot(R):
    """Ma tran quay -> vector quay (truc * goc)."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-6:                      # gan 180 do
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.maximum(np.diag(A), 0))
        k[np.argmax(k)] = k.max()
        i = np.argmax(k)
        k = A[:, i] / np.sqrt(A[i, i])
        return th * k / np.linalg.norm(k)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return th * w


def quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


# ------------------------------------------------------------------- lop chinh
_I6 = np.eye(6)


class URKin:
    def __init__(self, xml_path='ur_scene.xml'):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.joint_names = {s: [f'ur_joint_{j}_{s}' for j in JOINT_ORDER] for s in SIDES}
        self.qadr, self.dadr, self.lo, self.hi, self.jid = {}, {}, {}, {}, {}
        for s in SIDES:
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names[s]]
            self.jid[s] = ids
            self.qadr[s] = np.array([m.jnt_qposadr[i] for i in ids])
            self.dadr[s] = np.array([m.jnt_dofadr[i] for i in ids])
            self.lo[s] = m.jnt_range[ids, 0].copy()
            self.hi[s] = m.jnt_range[ids, 1].copy()
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f'tcp_{s}') for s in SIDES}

    # ------------------------------------------------ dong hoc thuan (MuJoCo)
    def fk(self, side, q):
        """Dong hoc thuan bang MuJoCo: q (NJ,) -> (p (3,), R (3,3)) cua TCP trong he toa do the gioi."""
        self.d.qpos[self.qadr[side]] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        s = self.site[side]
        return self.d.site_xpos[s].copy(), self.d.site_xmat[s].reshape(3, 3).copy()

    # --------------------- dong hoc thuan tu tinh (tich cac ma tran bien doi)
    def fk_chain(self, side, q):
        """Dong hoc thuan tu tinh: T = T_1 Rz(q1) T_2 Rz(q2) ... T_tcp, doc T_i tu cay co the (URDF/MJCF)."""
        m = self.m
        b = m.site_bodyid[self.site[side]]
        chain = []
        while b != 0:
            chain.append(b)
            b = m.body_parentid[b]
        chain.reverse()                          # tu goc den gripper
        qmap = {self.jid[side][k]: q[k] for k in range(NJ)}
        T = np.eye(4)
        for b in chain:
            T = T @ make_T(quat_to_mat(m.body_quat[b]), m.body_pos[b])
            for j in range(m.njnt):
                if m.jnt_bodyid[j] == b and j in qmap:
                    axis = m.jnt_axis[j] / np.linalg.norm(m.jnt_axis[j])
                    T = T @ make_T(exp_rot(axis * qmap[j]), np.zeros(3))
        s = self.site[side]
        T = T @ make_T(np.eye(3), m.site_pos[s])
        return T[:3, 3].copy(), T[:3, :3].copy()

    # ------------------------------------------------------------ Jacobian
    def jac(self, side, q, fk_done=False):
        """Jacobian hinh hoc 6x6 (3 dong dau: van toc dai, 3 dong sau: van toc goc, he the gioi)."""
        if not fk_done: self.fk(side, q)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site[side])
        return np.vstack([jp[:, self.dadr[side]], jr[:, self.dadr[side]]])

    # ------------------------------------------------- dong hoc nghich (DLS)
    def ik(self, side, p_t, R_t, q0, q_ref=None, max_iter=300, tol_p=1e-4, tol_r=1e-3,
           lam=0.01, step_max=0.3, k_null=0.0, w_yaw=1.0):
        """Dong hoc nghich so (Damped Least Squares), tay 6 khop (khong du thua: khong gian null rong).
        Tra ve (q, thanh_cong, so_vong_lap, sai_so_vi_tri, sai_so_goc)."""
        q = np.array(q0, dtype=float)
        q_ref = q.copy() if q_ref is None else np.asarray(q_ref, dtype=float)
        lo, hi = self.lo[side], self.hi[side]
        for it in range(max_iter + 1):
            p, R = self.fk(side, q)
            e = np.concatenate([p_t - p, log_rot(R_t @ R.T)])
            e[5] *= w_yaw                                      # w_yaw < 1: cho phep lech goc quay quanh truc z the gioi (yaw)
            ep, er = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
            if ep < tol_p and er < tol_r:
                return q, True, it, ep, er
            if it == max_iter:
                break
            if it % 20 == 0:                                  # het tien trien (ket o gioi han khop / gan ky di) -> bo som, khong chay het max_iter
                m_ = ep + er
                if it > 0 and m_ > 0.97 * m_old:
                    return q, False, it, ep, er
                m_old = m_
            J = self.jac(side, q, fk_done=True)          # fk(q) vua goi o tren: khong tinh lai
            J[5, :] *= w_yaw
            lam2 = lam ** 2 + 0.1 * (ep ** 2 + er ** 2)       # giam chan thich nghi: gan nghiem -> giam chan -> hoi tu nhanh
            JJt = J @ J.T
            dq = J.T @ np.linalg.solve(JJt + lam2 * _I6, e)
            if k_null > 0:                                    # khong gian null (6 khop: rong, k_null = 0 mac dinh)
                v_ = k_null * (q_ref - q)                     # N v = v - J^T (J J^T)^-1 J v  (= (I - pinv(J) J) v khi J du hang; nhanh hon pinv/SVD)
                dq += v_ - J.T @ np.linalg.solve(JJt + 1e-10 * _I6, J @ v_)
            mx = np.max(np.abs(dq))
            if mx > step_max:
                dq *= step_max / mx
            q = np.minimum(np.maximum(q + dq, lo), hi)
        return q, False, max_iter, ep, er

    def ik_multi(self, side, p_t, R_t, q0, n_restart=10, seed=0, **kw):
        """IK co khoi tao lai: thu q0 truoc, neu khong hoi tu thi thu them cac q0 ngau nhien trong gioi han khop."""
        rng = np.random.default_rng(seed)
        best = self.ik(side, p_t, R_t, q0, **kw)
        if best[1]:
            return best
        for _ in range(n_restart):
            q_try = sample_seed(rng)
            sol = self.ik(side, p_t, R_t, q_try, q_ref=q0, **kw)
            if sol[1]:
                return sol
            if sol[3] + sol[4] < best[3] + best[4]:
                best = sol
        return best

    # ------------------------------------------------------------- quy dao
    @staticmethod
    def quintic(q0, q1, T, dt=0.01):
        """Quy dao khong gian khop, da thuc bac 5: q(t)=q0+(10t^3-15t^4+6t^5)(q1-q0), t=tau/T.
        Tra ve t (N,), q (N,6), qd (N,6)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        t = np.linspace(0, T, int(round(T / dt)) + 1)
        tau = t / T
        s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
        return t, q0 + np.outer(s, q1 - q0), np.outer(ds, q1 - q0)

    def cartesian_line(self, side, p0, R0, p1, R1, q_start, T, dt=0.01, q_ref=None, stop_on_fail=False, **ik_kw):
        """Quy dao khong gian lam viec: TCP di thang tu (p0,R0) den (p1,R1), tien trinh s(t) bac 5,
        goc quay noi suy theo truc-goc; moi diem giai IK, lay nghiem diem truoc lam khoi tao."""
        t = np.linspace(0, T, int(round(T / dt)) + 1)
        tau = t / T
        s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        w = log_rot(R1 @ R0.T)
        q = np.array(q_start, float)
        out, ok = [], True
        for si in s:
            p = p0 + si * (p1 - p0)
            R = exp_rot(si * w) @ R0
            q, good, *_ = self.ik(side, p, R, q, q_ref=(q_start if q_ref is None else q_ref), max_iter=100, **ik_kw)
            ok &= good
            out.append(q.copy())
            if stop_on_fail and not good: break          # da that bai: bo cac diem con lai (ket qua khong dung nua)
        return t, np.array(out), ok
