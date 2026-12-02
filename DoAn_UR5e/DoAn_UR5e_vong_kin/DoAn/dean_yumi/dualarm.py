"""PHAN 2 - Phoi hop hai tay: dong bo thoi gian, gioi han khop/van toc, tranh va cham giua hai canh tay.

Co so (xem CO_SO_NGUYEN_LY.md):
  - Dong bo: hai tay dung CHUNG luat thoi gian s(t) (da thuc bac 5) va CHUNG thoi gian moi doan -> bat dau/ket thuc cung luc.
  - Gioi han khop: q trong [q_min, q_max] cua mo hinh; van toc |dq/dt| <= qd_max, neu vuot thi keo dai thoi gian doan.
  - Tranh va cham: moi canh tay duoc xap xi bang chuoi cac HINH TRU CO DAU BAN CAU (capsule) noi cac goc toa do khop;
    khoang cach giua hai capsule = khoang cach giua hai doan thang - tong ban kinh (thuat toan cua Ericson, Real-Time
    Collision Detection). Yeu cau khoang cach hai tay >= d_safe doc quy dao.
  Ghi chu: khong dung truc tiep mesh vi file STL link_6 chua cac tam giac suy bien nam xa than link (bao loi bi phinh to)."""
import numpy as np
import mujoco
from ur_kin import SIDES


def seg_seg_dist(p1, q1, p2, q2):
    """Khoang cach nho nhat giua doan thang p1q1 va p2q2 (Ericson, Real-Time Collision Detection, muc 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-12
    if a <= eps and e <= eps:
        return np.linalg.norm(p1 - p2)
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t))


class DualArmSafety:
    def __init__(self, K, qd_max=np.radians(90.0), d_safe=0.02, r_link=0.05, r_tool=0.045):
        self.K, self.m = K, K.m
        self.d = mujoco.MjData(self.m)
        self.qd_max, self.d_safe = qd_max, d_safe
        m = self.m
        self.chain = {}
        for s in SIDES:
            ids = []
            for b in range(m.nbody):
                n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ''
                if (n.startswith('ur_link_') and n.endswith('_' + s)) or n == f'gripper_{s}_base':
                    ids.append(b)
            self.chain[s] = sorted(ids)               # thu tu long nhau = thu tu chuoi dong hoc
        npts = len(self.chain['l']) + 1                # cac goc khop + TCP
        # ban kinh tung doan (UR5e: than de/vai ~6 cm, canh tay tren/duoi ~5 cm, co tay ~4,5 cm; doan cuoi = gripper)
        r_seg = [0.06, 0.06, 0.055, 0.05, 0.045, 0.045, 0.045]
        self.radius = np.array((r_seg + [r_link] * npts)[:npts - 2] + [r_tool])
        self.table_top = 0.0

    def _pose(self, q):
        for s in SIDES:
            self.d.qpos[self.K.qadr[s]] = q[s]
        mujoco.mj_kinematics(self.m, self.d)

    def skeleton(self, s):
        pts = [self.d.xpos[b].copy() for b in self.chain[s]] + [self.d.site_xpos[self.K.site[s]].copy()]
        return np.array(pts)

    def clearance(self, q):
        """q = {'l': q7, 'r': q7} -> (khoang cach be mat nho nhat giua hai tay, khoang cach nho nhat tu cac link toi mat ban) [m]."""
        self._pose(q)
        P = {s: self.skeleton(s) for s in SIDES}
        d_arm = 9.0
        for i in range(len(P['l']) - 1):
            for j in range(len(P['r']) - 1):
                if i < 2 and j < 2:          # hai doan vai (co dinh tren than robot) luon cach nhau mot khoang khong doi
                    continue
                dd = seg_seg_dist(P['l'][i], P['l'][i + 1], P['r'][j], P['r'][j + 1]) - self.radius[i] - self.radius[j]
                d_arm = min(d_arm, dd)
        d_tab = min(P[s][k, 2] - self.radius[min(k, len(self.radius) - 1)] - self.table_top
                    for s in SIDES for k in range(1, len(P[s]) - 2))     # bo qua doan gripper (phai cham sat vai)
        return d_arm, d_tab

    def joint_limit_ok(self, Q, tol=1e-6):
        return all(np.all(Q[s] >= self.K.lo[s] - tol) and np.all(Q[s] <= self.K.hi[s] + tol) for s in SIDES)

    def vel_scale(self, Q, dt):
        """He so keo dai thoi gian can thiet de |dq/dt| <= qd_max (>= 1)."""
        r = 0.0
        for s in SIDES:
            if len(Q[s]) > 1:
                r = max(r, np.abs(np.diff(Q[s], axis=0) / dt).max() / self.qd_max)
        return max(1.0, r)

    def check_plan(self, Q, dt, stride=5):
        n = len(Q['l'])
        d_arm, d_tab = 9.0, 9.0
        for i in range(0, n, stride):
            a, t = self.clearance({s: Q[s][i] for s in SIDES})
            d_arm, d_tab = min(d_arm, a), min(d_tab, t)
        qd = max(np.abs(np.diff(Q[s], axis=0) / dt).max() for s in SIDES)
        return dict(min_arm_dist=d_arm, min_table_clear=d_tab, max_qd=qd, limit_ok=bool(self.joint_limit_ok(Q)),
                    vel_ok=bool(qd <= self.qd_max * 1.001), collision_free=bool(d_arm >= self.d_safe and d_tab > 0))
