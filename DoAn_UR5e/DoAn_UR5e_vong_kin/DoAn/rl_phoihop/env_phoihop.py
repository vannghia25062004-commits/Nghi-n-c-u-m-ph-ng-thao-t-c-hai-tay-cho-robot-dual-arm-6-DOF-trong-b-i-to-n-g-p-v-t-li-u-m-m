"""Moi truong RL PHOI HOP HAI TAY + TRANH VA CHAM (khong co vai, chi dong hoc + capsule).

Thay cho phan 'phoi hop' viet tay cua planner (dung chung luat thoi gian s(t), kiem tra d_safe), RL tu quyet dinh:
  - toc do tien (rate) cua tung tay doc duong tham chieu  -> dong bo / nhuong duong
  - do lech ngang dy va do nang dz cua TCP so voi duong tham chieu (chi duoc lech giua cac diem kep va tha)
Phan con lai (dong hoc nghich DLS, gioi han khop/van toc, mo hinh capsule) lay tu ur_kin.py / dualarm.py.

Duong tham chieu = duong TCP cua planner hien co (diem kep, nang, cung mang, ha, tha). Kich ban:
  'fwd'   : gap doi (hai tay doi xung qua y = 0, khong chen nhau)  -> kich ban that cua do an
  'cross' : hai tay DOI CHO (tay trai mang sang phia phai va nguoc lai) -> hai duong cat nhau, de kiem tra phoi hop
"""
import sys, os
HERE_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE_, '..', 'dean_yumi'))
import numpy as np
from ur_kin import URKin, exp_rot, log_rot, SIDES
from dualarm import DualArmSafety

DT_C = 0.1            # chu ky dieu khien RL (s)
NSUB = 5              # so buoc con DLS trong moi chu ky
T_REF = 15.1          # thoi gian cua duong tham chieu (s) o toc do danh dinh
QD_MAX = np.radians(90.0)
D_SAFE = 0.02
OBS_DIM = 24
ACT_DIM = 6
IDX_LIFT0, IDX_LOWER0 = 151, 405          # doan tay doi cho (chi dung cho kich ban 'cross')


def smooth(x):
    x = np.clip(x, 0, 1)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


class DualEnv:
    def __init__(self, refs, scenarios=('fwd',), seed=0, max_steps=400, xml=None, unit_cwd=None):
        unit_cwd = unit_cwd or os.path.join(HERE_, '..', 'dean_yumi'); xml = xml or os.path.join(unit_cwd, 'ur_scene.xml')
        cwd = os.getcwd(); os.chdir(unit_cwd)
        self.K = URKin(xml); self.safe = DualArmSafety(self.K)
        os.chdir(cwd)
        self.refs, self.scenarios = refs, scenarios
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps

    # ------------------------------------------------------------------ duong tham chieu
    def _build_ref(self, ref, scenario):
        P = {s: ref['p'][s].copy() for s in SIDES}
        if scenario == 'narrow':
            n = len(P['l']); i = np.arange(n)
            w = smooth((i - IDX_LIFT0) / float(IDX_LOWER0 - IDX_LIFT0)); w[i > IDX_LOWER0] = 1.0
            for s in SIDES:
                y0 = ref['p'][s][0, 1]; P[s][:, 1] = y0 + w * (np.sign(y0) * self.yend - y0)
        if scenario == 'cross':
            n = len(P['l']); i = np.arange(n)
            w = smooth((i - IDX_LIFT0) / float(IDX_LOWER0 - IDX_LIFT0))
            w[i > IDX_LOWER0] = 1.0
            for s in SIDES:
                P[s][:, 1] = P[s][:, 1] + w * (-2.0 * ref['p'][s][0, 1])
        return P

    def _ref_at(self, s, phi):
        f = np.clip(phi, 0, 1) * (self.N - 1)
        i0 = int(np.floor(f)); i1 = min(i0 + 1, self.N - 1); a = f - i0
        return (1 - a) * self.P[s][i0] + a * self.P[s][i1], self.ref['R'][s][int(round(f))]

    def _mask(self, phi):
        i = np.clip(phi, 0, 1) * (self.N - 1)
        return float(np.clip(min(abs(i - self.ref['gi']), abs(i - self.ref['ri'])) / 50.0, 0, 1))

    # ------------------------------------------------------------------ reset / obs
    def reset(self, ref=None, scenario=None):
        self.ref = ref if ref is not None else self.refs[self.rng.integers(len(self.refs))]
        self.scenario = scenario if scenario is not None else self.scenarios[self.rng.integers(len(self.scenarios))]
        self.yend = float(self.rng.uniform(0.03, 0.08))
        self.P = self._build_ref(self.ref, self.scenario); self.N = len(self.P['l'])
        self.q = {s: self.ref['Q'][s][0].copy() for s in SIDES}
        self.phi = {s: 0.0 for s in SIDES}
        self.last = {s: np.array([1.0, 0.0, 0.0]) for s in SIDES}     # rate, dy, dz
        self.off_s = {s: np.zeros(2) for s in SIDES}                  # do lech (dy, dz) da loc (mo phong gioi han toc do lech)
        self.offmag = {s: 0.0 for s in SIDES}; self.hist = {s: [self.q[s].copy()] for s in SIDES}; self.phih = {s: [0.0] for s in SIDES}; self.ev = {}
        self.t = 0; self.clip_prev = 0; self.min_clear = 9.0; self.n_close = 0; self.n_clip = 0; self.err_g = {}; self.err_r = {}
        self.max_err = 0.0
        self.clear, _ = self.safe.clearance(self.q); self.dclear = 0.0
        return self._obs()

    def _tcp(self, s):
        return self.K.fk(s, self.q[s])[0]

    def _obs(self):
        o = []
        for s in SIDES:
            p = self._tcp(s); pr, _ = self._ref_at(s, self.phi[s]); pf, _ = self._ref_at(s, self.phi[s] + 0.05)
            o += [self.phi[s], *((p - pr) / 0.05), *((pf - p) / 0.1), self.last[s][0] - 1.0, self.last[s][1] / 0.08, self.last[s][2] / 0.08]
        pl, pr_ = self._tcp('l'), self._tcp('r')
        o += [*((pl - pr_) / 0.3), self.phi['l'] - self.phi['r']]   # KHONG co do ho/capsule trong quan sat
        return np.array(o, dtype=np.float32)

    # ------------------------------------------------------------------ buoc
    def decode(self, a):
        a = np.clip(a, -1, 1)
        rate = np.clip(1.0 + 0.6 * a[0:2], 0.0, 1.6)
        dy = 0.08 * a[2:4]; dz = 0.08 * np.clip(a[4:6], 0.0, 1.0)
        return {'l': (rate[0], dy[0], dz[0]), 'r': (rate[1], dy[1], dz[1])}

    def step(self, a, act=None):
        """a in [-1,1]^6 (hoac dung act = {'l':(rate,dy,dz),'r':...} truc tiep). Tra ve obs, reward, done, info."""
        cmd = act if act is not None else self.decode(np.asarray(a, float))
        dphi = {}
        for s in SIDES:
            rate, dy, dz = cmd[s]
            m = self._mask(self.phi[s])
            self.off_s[s] = 0.6 * self.off_s[s] + 0.4 * np.array([dy, dz])
            off = np.array([0.0, self.off_s[s][0] * m, self.off_s[s][1] * m]); self.offmag[s] = (abs(off[1]) + abs(off[2])) / 0.08
            pt, Rt = self._ref_at(s, self.phi[s]); target = pt + off
            p0 = self._tcp(s); err0 = np.linalg.norm(target - p0)
            gate = float(np.clip(1.0 - err0 / 0.06, 0.0, 1.0))
            ph0 = self.phi[s]
            self.phi[s] = min(1.0, self.phi[s] + rate * DT_C / T_REF * gate)
            pt, Rt = self._ref_at(s, self.phi[s]); target = pt + off
            dts = DT_C / NSUB
            for _ in range(NSUB):
                p, R = self.K.fk(s, self.q[s])
                ev = np.clip(2.0 * (target - p) / dts * 0.2, -1.0, 1.0)          # van toc dai (m/s)
                ew = log_rot(Rt @ R.T) * 2.0
                ew_n = np.linalg.norm(ew)
                if ew_n > 1.0: ew = ew / ew_n
                J = self.K.jac(s, self.q[s], fk_done=True)
                lam2 = 0.01 ** 2 + 0.002
                dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), np.concatenate([ev, ew])) * dts
                mx = np.max(np.abs(dq)) / dts
                if mx > QD_MAX:
                    dq *= QD_MAX / mx; self.n_clip += 1
                self.q[s] = np.clip(self.q[s] + dq, self.K.lo[s], self.K.hi[s])
                self.hist[s].append(self.q[s].copy()); self.phih[s].append(ph0 + (self.phi[s] - ph0) * (_ + 1) / NSUB)
            dphi[s] = self.phi[s] - ph0
            err = np.linalg.norm(self._tcp(s) - target)
            self.max_err = max(self.max_err, err)
            gi, ri = self.ref['gi'] / (self.N - 1), self.ref['ri'] / (self.N - 1)
            if ph0 < gi <= self.phi[s]: self.err_g[s] = np.linalg.norm(self._tcp(s) - self.ref['p'][s][self.ref['gi']] - (self.P[s][self.ref['gi']] - self.ref['p'][s][self.ref['gi']]))
            if ph0 < ri <= self.phi[s]: self.err_r[s] = np.linalg.norm(self._tcp(s) - self.P[s][self.ref['ri']])
            self.last[s] = np.array([rate, dy, dz])
            if ph0 < gi <= self.phi[s]: self.ev[('g', s)] = len(self.hist[s]) - 1
            if ph0 < ri <= self.phi[s]: self.ev[('r', s)] = len(self.hist[s]) - 1
        clear, d_tab = self.safe.clearance(self.q)
        self.dclear = clear - self.clear; self.clear = clear
        self.min_clear = min(self.min_clear, clear)
        self.t += 1
        r = 5.0 * (dphi['l'] + dphi['r']) - 0.05 - 0.3 * abs(self.phi['l'] - self.phi['r']) * DT_C
        r -= 0.1 * (self.n_clip - self.clip_prev); self.clip_prev = self.n_clip
        r -= (0.6 if clear > 0.10 else 0.1) * (self.offmag['l'] + self.offmag['r'])      # chi lech khi that su can tranh
        r -= 1.0 * abs(self.phi['l'] - self.phi['r'])
        if clear < 0.08:
            r -= 2.0 * (0.08 - clear) / 0.08
        if clear < D_SAFE:
            r -= 3.0; self.n_close += 1
        if d_tab < 0.0: r -= 1.0
        done, info = False, {}
        if clear < -0.005:
            r -= 20.0; done = True; info['crash'] = True
        both = self.phi['l'] >= 1.0 and self.phi['r'] >= 1.0
        if both:
            ok = all(self.err_g.get(s, 9) < 0.006 and self.err_r.get(s, 9) < 0.006 for s in SIDES)
            r += 5.0 if ok else 0.0; done = True; info['complete'] = True; info['acc_ok'] = ok
        if self.t >= self.max_steps and not done:
            r -= 5.0; done = True; info['timeout'] = True
        if done:
            info.update(T=self.t * DT_C, min_clear=self.min_clear, n_close=self.n_close, n_clip=self.n_clip, max_err=self.max_err,
                        err_g=max(self.err_g.values()) if self.err_g else 9.0, err_r=max(self.err_r.values()) if self.err_r else 9.0,
                        sync=abs(self.phi['l'] - self.phi['r']))
        return self._obs(), float(r), done, info
