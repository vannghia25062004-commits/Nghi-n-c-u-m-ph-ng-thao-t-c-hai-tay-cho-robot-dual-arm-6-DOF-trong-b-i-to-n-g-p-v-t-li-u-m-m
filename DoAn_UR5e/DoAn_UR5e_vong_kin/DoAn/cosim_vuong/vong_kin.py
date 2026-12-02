# -*- coding: utf-8 -*-
"""VONG KIN thi giac khi tay DANG GAP (chay trong camera_server.py khi VONG_KIN=1, mac dinh bat).

Nguyen ly (giong robot that):
  1) Camera nhin dau kep (va goc vai dang giu) moi 0,1 s. Do co SAI SO (nhieu, lech hieu chuan camera) va TRE (mac dinh 0,1 s).
  2) Moi lan co khung hinh, may chu uoc luong "nhieu loan" ma ke hoach khong biet: d = vi tri do - (vi tri ke hoach + phan da bu - do tre dong hoc tau).
     Day la bo quan sat nhieu loan (khong phai tich phan tho): phan da bu c da biet nen khong dao dong du do tre.
  3) Loc thong thap d, dat c = -d (them thanh phan -truot, neu goc vai troi khoi ngon kep), GIAI LAI IK chi cho phan quy dao CON LAI
     (bat dau sau MARGIN mau de kip truoc khi Simulink doc), chuyen muot trong RAMP mau. KHONG lap lai ca ke hoach.
  4) Kiem tra an toan (gioi han khop, toc do, va cham tay-tay/tay-ban) tren quy dao moi; vi pham -> TU CHOI ban cap nhat, giu quy dao cu.
Simulink nhan ban cap nhat qua resp.mat (camera_update.m) va thay bang Q moi.
"""
import os, time, numpy as np

DT = 0.02                                       # buoc bang goc khop (s), dung nhu camera_plan.m (DTP)
SIDES = ('l', 'r')
NJ = 6

def _env(k, v): return float(os.environ.get(k, v))
SIGMA_MM = _env('VK_SIGMA_MM', 2.5)             # do lech chuan phep do vi tri tren anh (mm)
BIAS_MM = _env('VK_BIAS_MM', 2.0)               # lech hieu chuan camera - robot (mm, co dinh, khong the bu)
LAT = _env('VK_LAT', 0.1)                       # tre cua phep do (s): chup + xu ly
TAU_EST = _env('VK_TAU', 0.05)                  # do tre dong hoc cua co cau chap hanh (s) (da nhan dang)
ALPHA = _env('VK_ALPHA', 0.4)                   # he so loc thong thap cho uoc luong nhieu loan
MARGIN = int(_env('VK_MARGIN', 25))             # chi sua cac mau cach hien tai >= MARGIN (0,5 s)
RAMP = int(_env('VK_RAMP', 25))                 # so mau chuyen muot giua bu cu va bu moi
CMAX = _env('VK_CMAX_MM', 40.0) / 1000.0        # chan tren do bu (m)
SLIP_DEAD = _env('VK_SLIP_DEAD_MM', 3.0) / 1000.0


def smooth(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)


class ExecModel:
    """Mo hinh thuc thi cua robot that (phai TRUNG voi doan EXEC trong camera_plan.m): do tre bac 1 tau + lech goc khop co dinh (hieu chuan).
    q_cmd (12, do) -> q_thuc (12, do)."""
    def __init__(self, tau=0.05, dq_deg=None):
        self.tau = tau; self.dq = np.zeros(12) if dq_deg is None else np.asarray(dq_deg, float); self.qf = None; self.tp = 0.0
    def step(self, q_cmd, t):
        q = np.asarray(q_cmd, float)
        if self.qf is None: self.qf = q.copy(); self.tp = t
        dt = max(t - self.tp, 0.0); self.tp = t
        self.qf = self.qf + (q - self.qf) * (1.0 - np.exp(-dt / self.tau))
        return self.qf + self.dq


class CamModel:
    """Camera nhin dau kep + goc vai: lay gia tri that tu khung hinh (qm, V), them lech co dinh + nhieu Gauss, tra ve gia tri cua LAT giay truoc.
    (Ngoai doi: thay bang bo phat hien dau kep / goc vai tren anh.)"""
    def __init__(self, rng, sigma=SIGMA_MM / 1000.0, bias=BIAS_MM / 1000.0, lat=LAT):
        self.rng, self.sigma, self.lat = rng, sigma, lat; self.h = []
        b = rng.normal(size=3); self.bias = bias * b / np.linalg.norm(b)
    def push(self, t, p, corner):
        self.h.append((t, {s: p[s].copy() for s in SIDES}, {s: corner[s].copy() for s in SIDES}))
        self.h = self.h[-12:]
    def get(self, t):
        td = t - self.lat; cand = [x for x in self.h if x[0] <= td + 1e-9]
        if not cand: return None
        t_, p, c = cand[-1]; n = lambda: self.rng.normal(0, self.sigma, 3)
        return t_, {s: p[s] + self.bias + n() for s in SIDES}, {s: c[s] + self.bias + n() for s in SIDES}


class Corrector:
    def __init__(self, K, safe, r, pad, rng=None, log=print):
        self.K, self.safe, self.log = K, safe, log; self.rng = np.random.default_rng(0) if rng is None else rng
        Ql, Qr = r['Qr']; self.n = n = len(Ql)
        self.Qcur = {'l': Ql.copy(), 'r': Qr.copy()}; self.Qref = {'l': Ql.copy(), 'r': Qr.copy()}
        self.G = r['G'].copy(); self.GR = r['GR'].copy(); self.est = r['est']; self.uv = r['uv']
        plan = r['plan']; nb = n - len(plan['Q']['l']) - pad
        self.phases = ['base'] * nb + list(plan['phases']) + ['pad'] * pad
        self.pref = {s: np.array([K.fk(s, q)[0] for q in self.Qref[s]]) for s in SIDES}
        self.Rref = {s: [K.fk(s, q)[1] for q in self.Qref[s]] for s in SIDES}
        self.c = {s: np.zeros((n, 3)) for s in SIDES}                       # phan da bu cua tung mau
        self.cam = CamModel(self.rng); self.d_f = {s: np.zeros(3) for s in SIDES}; self.slip_f = {s: np.zeros(2) for s in SIDES}
        gi = {s: np.flatnonzero(self.G[:, 0 if s == 'l' else 1] > 0.5) for s in SIDES}
        self.g_on = {s: int(gi[s][0]) for s in SIDES}; self.g_off = {s: int(gi[s][-1]) for s in SIDES}
        self.idx = r['idx']; self.o_acc = {s: [] for s in SIDES}; self.o = {s: None for s in SIDES}
        self.t0 = None; self.n_upd = 0; self.n_rej = 0; self.t_ik = 0.0; self.last_row = -1; self.hist = []

    # ------------------------------------------------------------------ do
    def _tcp(self, q12deg):
        q = np.radians(np.asarray(q12deg, float)); return {'l': self.K.fk('l', q[:NJ])[0], 'r': self.K.fk('r', q[NJ:2 * NJ])[0]}

    def _row_interp(self, arr, k):
        k = float(np.clip(k, 0, self.n - 1.001)); k0 = int(k); f = k - k0; return arr[k0] * (1 - f) + arr[k0 + 1] * f

    def on_frame(self, t, V, q12deg, t0):
        """Goi cho MOI khung hinh khi st = 1. Tra ve dict (Q,G,GR,n,est,uv,upd) neu co quy dao moi, nguoc lai None."""
        if self.t0 is None: self.t0 = t0
        p_true = self._tcp(q12deg)
        corner = {s: V[self.idx[s]][:, :].mean(0) for s in SIDES}
        self.cam.push(t, p_true, corner)
        m = self.cam.get(t)
        if m is None: return None
        td, pm, cm = m; kd = (td - self.t0) / DT; k_now = (t - self.t0) / DT
        if kd < 1 or kd > self.n - 3: return None
        # ---- 1) uoc luong nhieu loan tu TCP
        for s in SIDES:
            if kd > self.g_off[s] + 5: continue                                   # da tha: ngung uoc luong
            tgt = self.pref[s] + self.c[s]; pk = self._row_interp(tgt, kd); v = (self._row_interp(tgt, kd + 1) - self._row_interp(tgt, kd - 1)) / (2 * DT)
            d = pm[s] - (pk - TAU_EST * v)
            self.d_f[s] = (1 - ALPHA) * self.d_f[s] + ALPHA * d if self.hist else d
            # ---- 2) truot cua goc vai so voi ngon kep (chi khi dang giu)
            if self.g_on[s] + 10 <= kd <= self.g_off[s]:
                rel = (cm[s] - pm[s])[:2]
                if kd <= self.g_on[s] + 25: self.o_acc[s].append(rel); self.o[s] = np.mean(self.o_acc[s], axis=0)
                elif self.o[s] is not None:
                    sl = rel - self.o[s]
                    self.slip_f[s] = (1 - ALPHA) * self.slip_f[s] + ALPHA * sl
        self.hist.append(td)
        if k_now < 2 or int(np.ceil(k_now + MARGIN)) >= self.n - 3: return None
        if all(k_now > self.g_off[s] + 5 for s in SIDES): return None          # ca hai tay da tha vai: chi con rut tay, khong can chinh xac -> KHONG phan hoi / giai IK lai nua (nhe may, chay nhanh hon)
        # ---- 3) quy dao moi cho phan con lai
        j0 = int(np.ceil(k_now + MARGIN)); newc = {}; nQ = {s: self.Qcur[s].copy() for s in SIDES}; t_ = time.time()
        for s in SIDES:
            tgt_c = -self.d_f[s].copy()
            sl = self.slip_f[s]; 
            if np.linalg.norm(sl) > SLIP_DEAD: tgt_c[:2] -= sl
            nrm = np.linalg.norm(tgt_c)
            if nrm > CMAX: tgt_c *= CMAX / nrm
            c_old = self.c[s][j0].copy(); cs = self.c[s].copy()
            for j in range(j0, self.n): cs[j] = c_old + (tgt_c - c_old) * smooth((j - j0) / RAMP)
            q = nQ[s][j0 - 1].copy(); ok_all = True
            for j in range(j0, self.n):
                qn, ok, _, _, _ = self.K.ik(s, self.pref[s][j] + cs[j], self.Rref[s][j], q, max_iter=30)
                if not ok: ok_all = False; break
                nQ[s][j] = qn; q = qn
            if not ok_all: self.n_rej += 1; self.log('[Vong kin] IK that bai -> bo ban cap nhat'); return None
            newc[s] = cs
        self.t_ik += time.time() - t_
        chk = self.safe.check_plan({s: nQ[s][j0 - 1:] for s in SIDES}, DT)
        if not (chk['limit_ok'] and chk['vel_ok'] and chk['collision_free']):
            self.n_rej += 1; self.log('[Vong kin] TU CHOI cap nhat (khong an toan): %s' % chk); return None
        self.Qcur = nQ; self.c = newc; self.n_upd += 1; self.last_row = j0
        return dict(Q=np.degrees(np.c_[self.Qcur['l'], self.Qcur['r']]), G=self.G, GR=self.GR, n=self.n, est=self.est, uv=self.uv, upd=True)
