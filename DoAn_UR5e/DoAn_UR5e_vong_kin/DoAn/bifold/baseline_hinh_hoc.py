"""BASELINE HINH HOC CO DIEN (khong hoc) cho cau hoi 4 cua thay: "nhan huan luyen tinh bang cong thuc hinh hoc -> mang hoc duoc gi
ma mot thuat toan do 4 goc hinh vuong khong lam duoc?"

Baseline (khong mang no-ron): anh camera -> tach vai bang tru nen (anh ban trong cung tu the tay) -> hinh chu nhat nho nhat (minAreaRect)
-> 4 goc, tam, truc canh -> 2 diem kep + 2 diem tha bang DUNG CONG THUC NHAN cua huan luyen (labels_world). Baseline KHONG doc cau lenh:
huong gap duoc CHO TRUOC (nhu mot nut chon huong). Hinh vuong khong cho biet huong gap, nen do goc thuan tuy khong tu chon duoc huong.
Cot phu: 'khong huong' (luon tren->xuong) va 'luat tu khoa' (doc chu bang luat viet tay) - chi de tham khao.
Baseline DUOC TAN DUNG cong thuc ma mang phai hoc, chi thay phan "nhin" bang hinh hoc.

Chay trong thu muc bifold (cung noi voi thu_ngoai_mau.py):
    python baseline_hinh_hoc.py --model ket_qua\\bifold_sig.pt --n 15 --out baseline_ketqua
    (bo --model neu chi muon chay baseline; them --full de baseline dung anh 640x480 thay vi 160x120 cua mang)
Ket qua: baseline_ketqua\\so_sanh.csv (moi nhom mot dong: sai so baseline va BiFold, mm), chi_tiet.csv, anh cac mau sai (>40 mm).
Chi dung phan nhin: khong chay Planner/tay voi (giong thu_ngoai_mau.py)."""
import argparse, os, re, csv, time, numpy as np, cv2

HALF = 0.15; Z_CLOTH = 0.002; IA_DEF = 0.002; IB_DEF = 0.011      # trung bifold_common / gapvai_core.RLMEAN
KEYS = ('up', 'down', 'left', 'right')
SIDE = {'top': 'T', 'upper': 'T', 'far': 'T', 'bottom': 'B', 'lower': 'B', 'near': 'B', 'left': 'L', 'right': 'R'}
FROM_TO = {('T', 'B'): 'down', ('B', 'T'): 'up', ('L', 'R'): 'right', ('R', 'L'): 'left'}


def parse_cmd(text):
    """Cau lenh tieng Anh -> huong gap trong anh ('up','down','left','right') hoac None (khong hieu). LUAT TU KHOA, khong hoc:
       1) hai tu chi canh/nua (top/bottom/left/right/upper/lower/near/far) xuat hien theo thu tu -> nguon -> dich;
       2) khong thi tu chi huong ro rang: upward(s)/downward(s), 'to the left/right'."""
    t = (text or '').lower()
    words = re.findall(r"[a-z]+", t)
    sides = [SIDE[w] for w in words if w in SIDE]
    if len(sides) >= 2 and (sides[0], sides[1]) in FROM_TO: return FROM_TO[(sides[0], sides[1])]
    if re.search(r'\bupwards?\b', t) or re.search(r'\bup\b', t): return 'up'
    if re.search(r'\bdownwards?\b', t) or re.search(r'\bdown\b', t): return 'down'
    m = re.search(r'\bto the (left|right)\b', t)
    if m: return m.group(1)
    return None


def seg_cloth(img, ref, thr=30, min_area=60):
    """Tach vai = pixel khac anh nen (ref) nhieu hon thr o it nhat 1 kenh; mo hinh thai 3x3; lay thanh phan lien thong lon nhat. Tra ve mask uint8 hoac None."""
    d = np.abs(img.astype(np.int16) - ref.astype(np.int16)).max(2)
    m = (d > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < min_area: return None
    return (lab == k).astype(np.uint8)


def labels(cx, cy, yaw_deg, ia=IA_DEF, ib=IB_DEF):
    """Giong het bifold_common.labels_world (de baseline khong phu thuoc gi ngoai cong thuc nhan)."""
    th = np.radians(yaw_deg); u = np.array([np.cos(th), np.sin(th)]); n = np.array([-np.sin(th), np.cos(th)])
    c = np.array([cx, cy]); a0 = c @ u - HALF; b0 = c @ n - HALF; b1 = c @ n + HALF
    pl = u * (a0 + ia) + n * (b1 - ib); pr = u * (a0 + ia) + n * (b0 + ib); L = 2 * HALF
    return np.array([pl, pr, pl + u * L, pr + u * L])


def baseline_estimate(img, ref, key, pix2xy, dirvec, scale=1.0, thr=30):
    """img, ref: anh RGB cung kich thuoc; key: huong gap ('up'...) hoac None (-> 'down', dung huong mac dinh cua mang); pix2xy: ham pixel(anh nho 160x120) -> (x,y) ban;
       dirvec: dict huong -> vector don vi (x,y) tuong ung; scale: he so doi pixel anh dung -> pixel anh nho. Tra ve dict(xy 4x2, ok, canh_mm, key_dung, uv_box)."""
    mask = seg_cloth(img, ref, thr)
    if mask is None: return dict(ok=False, xy=None, canh_mm=np.nan, key_dung=key, corners=None)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea); rect = cv2.minAreaRect(c); box = cv2.boxPoints(rect) * scale
    ys, xs = np.nonzero(mask); cen_uv = np.array([[(xs.mean() + 0.5) * scale, (ys.mean() + 0.5) * scale]])
    bxy = pix2xy(box); cxy = pix2xy(cen_uv)[0]
    e1 = bxy[1] - bxy[0]; e2 = bxy[2] - bxy[1]; canh = 1000 * 0.5 * (np.linalg.norm(e1) + np.linalg.norm(e2))
    th1 = np.arctan2(e1[1], e1[0]) % (np.pi / 2)                           # huong truc canh, mod 90 do
    cand = [th1 + k * np.pi / 2 for k in range(4)]
    kk = key if key in KEYS else 'down'
    j = int(np.argmax([np.dot([np.cos(a), np.sin(a)], dirvec[kk]) for a in cand]))
    yaw = float(np.degrees(cand[j]))
    return dict(ok=True, xy=labels(cxy[0], cxy[1], yaw), canh_mm=canh, key_dung=kk, uv_box=box, corners=bxy)


# ------------------------------------------------------------------ tu kiem tra khong can MuJoCo (anh gia lap)
def selftest():
    rng = np.random.default_rng(0); IW, IH = 160, 120; s = 0.0075
    for mir in (False, True):
        def p2x(uv, mir=mir):
            uv = np.atleast_2d(uv).astype(float)
            return np.c_[0.31 + (60 - uv[:, 1]) * s, (1 if mir else -1) * (uv[:, 0] - 80) * s]
        def x2p(xy, mir=mir):
            return np.c_[80 + (1 if mir else -1) * xy[:, 1] / s, 60 - (xy[:, 0] - 0.31) / s]
        ex = {'up': (-1.0, 0.0), 'down': (1.0, 0.0), 'left': (0.0, -1.0), 'right': (0.0, 1.0)}
        dirvec = {}
        for k, (a, b) in ex.items():
            v = p2x(np.array([[80 + 10 * a, 60 + 10 * b]])) - p2x(np.array([[80.0, 60.0]])); dirvec[k] = (v / np.linalg.norm(v))[0]
        errs = {k: [] for k in KEYS}
        for _ in range(60):
            cx, cy = 0.31 + rng.uniform(-0.05, 0.05), rng.uniform(-0.1, 0.1); yaw = rng.uniform(-10, 10) + 90 * rng.integers(4)
            col = rng.integers(20, 255, 3)
            while np.abs(col - np.array([170, 130, 95])).max() < 60: col = rng.integers(20, 255, 3)
            cr = []
            for sx in (-1, 1):
                for sy in (-1, 1): cr.append([sx * HALF, sy * HALF])
            cr = np.array([cr[0], cr[1], cr[3], cr[2]]); th = np.radians(yaw)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); w = cr @ R.T + [cx, cy]
            img = np.full((IH, IW, 3), (170, 130, 95), np.uint8); ref = img.copy()
            cv2.fillPoly(img, [np.round(x2p(w)).astype(np.int32)], tuple(int(x) for x in col))
            # huong that cua nhan = huong (key) ma ta cho; ta kiem tra baseline voi moi key va nhan = labels(cx,cy,yaw + goc xoay de huong key = huong cua u)
            for k in KEYS:
                r = baseline_estimate(img, ref, k, p2x, dirvec)
                # yaw cua nhan dung = goc u sao cho u cung huong dirvec[k] gan nhat (mod 90): tinh doc lap tu yaw that
                cands = [yaw + 90 * q for q in range(4)]
                yk = max(cands, key=lambda a: np.dot([np.cos(np.radians(a)), np.sin(np.radians(a))], dirvec[k]))
                gt = labels(cx, cy, yk)
                errs[k].append(1000 * np.linalg.norm(r['xy'] - gt, axis=1).max())
        print('gương=%s ' % mir + ' '.join('%s: TB %.1f max %.1f mm' % (k, np.mean(v), np.max(v)) for k, v in errs.items()))
    tests = {'fold the cloth in half from the top edge to the bottom edge': 'down', 'bring the bottom edge up to the top edge': 'up',
             'fold the left half of the cloth over the right half': 'right', 'fold the cloth to the left': 'left', 'fold the cloth upwards': 'up',
             'pull the upper edge of the cloth down to the lower edge': 'down', 'please fold it so the left meets the right': 'right',
             'flip the near half of the towel over upward': 'up', 'flip the right half of the towel over to the left': 'left',
             'please fold it so the top meets the bottom': 'down', 'fold the cloth diagonally': None, 'hello': None, 'do something': None}
    bad = [(t, parse_cmd(t), e) for t, e in tests.items() if parse_cmd(t) != e]
    print('parse_cmd: %d/%d dung' % (len(tests) - len(bad), len(tests)), bad)


# ------------------------------------------------------------------ chay thuc te (can MuJoCo + bifold_common)
def bang_chuan(rows, a):
    """Bang gon: trong vung huan luyen (cau da hoc, mau ban dau), baseline do goc vs BiFold. 'Dat' = ca 4 diem sai < 15 mm."""
    HUONG = {'up': 'Gap len', 'down': 'Gap xuong', 'left': 'Gap sang trai', 'right': 'Gap sang phai'}
    def tinh(v):
        bl = np.array([r['bl_err'] if r['bl_ok'] else np.inf for r in v]); blf = np.array([r['bl_fix_err'] if r['bl_ok'] else np.inf for r in v]); nn = np.array([r.get('nn_err', np.nan) for r in v])
        fin = bl[np.isfinite(bl)]
        return len(v), (fin.mean() if len(fin) else np.nan), (fin.max() if len(fin) else np.nan), 100 * np.mean(bl < 15), 100 * np.mean(blf < 15), np.nanmean(nn), np.nanmax(nn), 100 * np.nanmean(nn < 15), np.mean([r['bl_ms'] for r in v]), np.nanmean([r.get('nn_ms', np.nan) for r in v])
    W = 78
    print('\n' + '=' * W)
    print('  SO SANH TRONG VUNG HUAN LUYEN: BASELINE DO GOC va BIFOLD')
    print('  Vai trong dx +-0.05 m, dy +-0.10 m, yaw +-10 do (4 huong), cau lenh da hoc, mau ban dau')
    print('  Dat = ca 4 diem sai < 15 mm.  Baseline duoc cho truoc huong gap dung.')
    print('=' * W)
    print('  %-16s %6s | %-24s | %-24s' % ('', 'So lan', 'BASELINE do goc', 'BIFOLD'))
    print('  %-16s %6s | %8s %8s %6s | %8s %8s %6s' % ('', '', 'TB(mm)', 'Max(mm)', 'Dat', 'TB(mm)', 'Max(mm)', 'Dat'))
    print('-' * W)
    def hang(ten, v):
        n, bm, bx, bd, bf, nm, nx, nd, bms, nms = tinh(v)
        print('  %-16s %6d | %8.1f %8.1f %5.0f%% | %8.1f %8.1f %5.0f%%' % (ten, n, bm, bx, bd, nm, nx, nd))
        return bms, nms
    bms, nms = hang('Tat ca', rows)
    for k in ('up', 'down', 'left', 'right'):
        v = [r for r in rows if r.get('huong') == k]
        if v: hang(HUONG[k], v)
    print('-' * W)
    print('  Thoi gian xu ly moi anh: baseline %.0f ms, BiFold %.0f ms' % (bms, nms))
    print('=' * W)
    with open(os.path.join(a.out, 'chi_tiet_chuan.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, ['huong', 'dx', 'dy', 'yaw', 'text', 'bl_ok', 'bl_err', 'bl_fix_err', 'nn_err', 'bl_ms', 'nn_ms'], extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def main():
    from bifold_common import Cam, set_cloth, labels_world, phrase_from_uv, PHRASE, Z_CLOTH as ZC, IMG_W, IMG_H, REN_W, REN_H
    import bifold_common as BC, gapvai_core as G, mujoco
    from fold_task import FoldTask, TaskParams
    ap = argparse.ArgumentParser(); ap.add_argument('--model', default=None); ap.add_argument('--n', type=int, default=15); ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--out', default='baseline_ketqua'); ap.add_argument('--full', action='store_true'); ap.add_argument('--thr', type=int, default=30); ap.add_argument('--chi_goc', action='store_true', help='chi so sanh sai so 4 GOC mieng vai: baseline do goc vs BiFold (4 goc suy ra tu 2 diem kep)'); ap.add_argument('--chi_chuan', action='store_true', help='chi chay dieu kien chuan (trong vung huan luyen, cau da hoc, mau ban dau) va in bang gon')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    pred = None
    if a.model:
        from bifold_load import load_model; pred = load_model(a.model)
    rng = np.random.default_rng(a.seed)
    _P0 = TaskParams(cloth_yaw_deg=-4.0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); _P0.cloth_x += 0.03 + (G.BASE_X0 - G.FT_X0)
    from bifold_common import nominal_home
    HOME = nominal_home(_P0)                 # DUNG tu the cho co dinh cua camera_server / huan luyen (khong phai q_cur)
    P = TaskParams(cloth_yaw_deg=0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); P.cloth_x += G.BASE_X0 - G.FT_X0
    task = FoldTask(P); cam = Cam(task); m = task.m; DEFAULT_RGB = np.array(m.flex_rgba[0, :3]).copy()
    # kiem tra cong thuc nhan cua baseline trung labels_world
    for yw in (0.0, 37.0, 90.0, -8.0):
        L = labels_world(0.33, 0.04, yw); mine = labels(0.33, 0.04, yw, G.RLMEAN['inset_a'], G.RLMEAN['inset_b'])
        assert np.abs(mine - np.array([L['pick_l'], L['pick_r'], L['place_l'], L['place_r']])).max() < 1e-9, 'labels() khac labels_world'
    scale_full = IMG_W / REN_W
    c0 = np.array([[IMG_W / 2, IMG_H / 2]])
    dirvec = {}
    for k, (du, dv) in {'up': (0, -10), 'down': (0, 10), 'left': (-10, 0), 'right': (10, 0)}.items():
        v = cam.pix2xy(c0 + [du, dv], ZC) - cam.pix2xy(c0, ZC); dirvec[k] = (v / np.linalg.norm(v))[0]
    pix2xy = lambda uv: cam.pix2xy(uv, ZC)

    def render(full):
        if not full: return cam.render()
        cam.rend.update_scene(task.d, camera=cam.cam); return cam.rend.render().copy()
    def set_arms(dq):
        for s in 'lr': task.d.qpos[task.K.qadr[s]] = HOME[s] + dq[s]
    def case_images(dx, dy, yaw, rgb, dq):
        m.flex_rgba[0, :3] = DEFAULT_RGB if rgb is None else rgb
        set_arms(dq); set_cloth(task, G.BASE_X0 + 3.0, 3.0, 0.0); set_arms(dq); mujoco.mj_forward(m, task.d); ref_s = cam.render(); ref_f = render(True) if a.full else None
        set_cloth(task, G.BASE_X0 + dx, dy, yaw); set_arms(dq); mujoco.mj_forward(m, task.d); img_s = cam.render(); img_f = render(True) if a.full else None
        return img_s, ref_s, img_f, ref_f
    def truth(dx, dy, yaw):
        L = labels_world(G.BASE_X0 + dx, dy, yaw); XY = np.array([L['pick_l'], L['pick_r'], L['place_l'], L['place_r']])
        return XY, cam.proj(np.c_[XY, np.full(4, ZC)])
    def inside(uv): return not (uv[:, 0].min() < 3 or uv[:, 0].max() > IMG_W - 3 or uv[:, 1].min() < 3 or uv[:, 1].max() > IMG_H - 3)
    def key_of(uv):
        t = phrase_from_uv(uv, 0)
        for k, v in PHRASE.items():
            if t in v: return k

    UNSEEN = {'up': ['pull the lower edge of the cloth up to the upper edge', 'please fold it so the bottom meets the top', 'flip the near half of the towel over upward'],
              'down': ['pull the upper edge of the cloth down to the lower edge', 'please fold it so the top meets the bottom', 'flip the far half of the towel over downward'],
              'right': ['pull the left side of the cloth across to the right side', 'please fold it so the left meets the right', 'flip the left half of the towel over to the right'],
              'left': ['pull the right side of the cloth across to the left side', 'please fold it so the right meets the left', 'flip the right half of the towel over to the left']}
    OPP = {'up': 'down', 'down': 'up', 'left': 'right', 'right': 'left'}
    zero = {s: 0.0 for s in 'lr'}
    rows = []

    def run(group, detail, dx, dy, yaw, text_fn, rgb=None, cmd_yaw=None, dq=None):
        dq = zero if dq is None else dq
        img, ref, imgf, reff = case_images(dx, dy, yaw, rgb, dq)
        XYg, uvg = truth(dx, dy, yaw)
        if not inside(uvg): return
        key = key_of(uvg); text = text_fn(key)
        XYc = XYg if cmd_yaw is None else truth(dx, dy, cmd_yaw)[0]; uvc = uvg if cmd_yaw is None else truth(dx, dy, cmd_yaw)[1]
        r = dict(huong=key, group=group, detail=detail, dx=round(dx, 3), dy=round(dy, 3), yaw=round(yaw, 1), text=text, huong_hieu=parse_cmd(text))
        key_cmd = key_of(uvc)                                    # huong gap THAT can lam (theo huong duoc lenh)
        im_b, rf_b, sc_b = (imgf, reff, scale_full) if a.full else (img, ref, 1.0)
        t0 = time.perf_counter()
        b = baseline_estimate(im_b, rf_b, key_cmd, pix2xy, dirvec, scale=sc_b, thr=a.thr)          # BASELINE CHINH: do goc, huong gap CHO TRUOC (khong doc chu)
        r['bl_ms'] = 1000 * (time.perf_counter() - t0); r['bl_ok'] = b['ok']; r['canh_mm'] = b['canh_mm']
        err_of = lambda bb: 1000 * np.linalg.norm(bb['xy'] - XYc, axis=1).max() if bb['ok'] else np.nan
        r['bl_err'] = err_of(b)
        r['bl_fix_err'] = err_of(baseline_estimate(im_b, rf_b, None, pix2xy, dirvec, scale=sc_b, thr=a.thr))        # khong co huong: luon 'down' (tren xuong)
        r['bl_luat_err'] = err_of(baseline_estimate(im_b, rf_b, parse_cmd(text), pix2xy, dirvec, scale=sc_b, thr=a.thr))   # luat tu khoa (phu)
        uvb = None
        if pred is not None:
            t0 = time.perf_counter(); uv = pred.predict(img, text); r['nn_ms'] = 1000 * (time.perf_counter() - t0)
            xy = np.c_[uv, np.ones(4)] @ pred.A; r['nn_err'] = 1000 * np.linalg.norm(xy - XYc, axis=1).max()
        rows.append(r)
        if (r['bl_err'] > 40 or not b['ok']) or (pred is not None and r['nn_err'] > 40):
            im = cv2.cvtColor(cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
            for j in range(4):
                cv2.circle(im, (int(uvc[j, 0] * 4), int(uvc[j, 1] * 4)), 10, (0, 255, 0), 2)                                   # xanh la = nhan dung
                if b['ok']:
                    ub = cam.proj(np.c_[b['xy'][j:j + 1], [ZC]])[0]; cv2.circle(im, (int(ub[0] * 4), int(ub[1] * 4)), 7, (0, 255, 255), 2)   # vang = baseline
                if pred is not None: cv2.circle(im, (int(uv[j, 0] * 4), int(uv[j, 1] * 4)), 10, (0, 0, 255), 2)                # do = BiFold
            cv2.imwrite(os.path.join(a.out, 'xau_%s_%s_%03d.png' % (group, detail.replace(' ', '_')[:20], len(rows))), im)

    poses = [G.sample_pose_in(rng, G.TARGET_RANGE) for _ in range(a.n)]
    yawk = lambda p: p['yaw'] + 90.0 * int(rng.integers(4))
    base_phr = lambda k: PHRASE[k][0]
    if a.chi_goc:
        from bifold_common import pose_from_picks
        def corners_of(cx, cy, yaw):
            th = np.radians(yaw); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            loc = np.array([[-HALF, -HALF], [-HALF, HALF], [HALF, HALF], [HALF, -HALF]]); return loc @ R.T + np.array([cx, cy])
        def err_goc(est, tru):                      # 4 goc khong co thu tu co dinh: thu 8 cach ghep (4 xoay x 2 chieu), lay cach tot nhat; sai so = goc xa nhat (mm)
            best = 1e9
            for e in (est, est[::-1]):
                for k in range(4): best = min(best, np.linalg.norm(np.roll(e, k, axis=0) - tru, axis=1).max())
            return 1000 * best
        res = []
        for p in poses:
            dx, dy, yaw = p['dx'], p['dy'], yawk(p)
            img, ref, imgf, reff = case_images(dx, dy, yaw, None, zero)
            XYg, uvg = truth(dx, dy, yaw)
            if not inside(uvg): continue
            key = key_of(uvg); text = base_phr(key); tru = corners_of(G.BASE_X0 + dx, dy, yaw)
            im_b, rf_b, sc_b = (imgf, reff, scale_full) if a.full else (img, ref, 1.0)
            t0 = time.perf_counter(); b = baseline_estimate(im_b, rf_b, 'down', pix2xy, dirvec, scale=sc_b, thr=a.thr); t_bl = 1000 * (time.perf_counter() - t0)
            e_bl = err_goc(b['corners'], tru) if b['ok'] else np.inf
            e_nn = np.nan; t_nn = np.nan
            if pred is not None:
                t0 = time.perf_counter(); uv = pred.predict(img, text); t_nn = 1000 * (time.perf_counter() - t0)
                xy = np.c_[uv, np.ones(4)] @ pred.A; cx, cy, yw = pose_from_picks(xy[0], xy[1]); e_nn = err_goc(corners_of(cx, cy, yw), tru)
            res.append(dict(huong=key, dx=round(dx, 3), dy=round(dy, 3), yaw=round(yaw, 1), bl_goc_mm=e_bl, nn_goc_mm=e_nn, bl_ms=t_bl, nn_ms=t_nn))
        W = 70
        def hang(ten, v):
            v = np.array(v, float); f = v[np.isfinite(v)]
            print('  %-34s %6d %9.1f %10.1f %7.0f%%' % (ten, len(v), f.mean() if len(f) else float('nan'), f.max() if len(f) else float('nan'), 100 * np.mean(v < 15)))
        print('\n' + '=' * W)
        print('  SAI SO 4 GOC MIENG VAI: BASELINE DO GOC va BIFOLD')
        print('  Vai trong dx +-0.05 m, dy +-0.10 m, yaw +-10 do (4 huong), mau ban dau')
        print('  Sai so = goc xa nhat trong 4 goc (mm). Dat = sai so < 15 mm')
        print('=' * W)
        print('  %-34s %6s %9s %10s %8s' % ('', 'So lan', 'TB (mm)', 'Lon nhat', 'Dat'))
        print('-' * W)
        hang('Baseline do goc', [r['bl_goc_mm'] for r in res])
        if pred is not None: hang('BiFold (4 goc suy ra tu 2 diem kep)', [r['nn_goc_mm'] for r in res])
        print('-' * W)
        print('  Thoi gian xu ly moi anh: baseline %.0f ms%s' % (np.mean([r['bl_ms'] for r in res]), ', BiFold %.0f ms' % np.nanmean([r['nn_ms'] for r in res]) if pred is not None else ''))
        print('=' * W)
        with open(os.path.join(a.out, 'chi_tiet_goc.csv'), 'w', newline='', encoding='utf-8') as f:
            w_ = csv.DictWriter(f, list(res[0].keys())); w_.writeheader(); w_.writerows(res)
        return
    for p in poses: run('0_doi_chung', 'lenh cu, mau cu', p['dx'], p['dy'], yawk(p), base_phr)
    for i in range(0 if a.chi_chuan else 3):
        for p in poses: run('1_lenh_moi', 'cach noi %d' % (i + 1), p['dx'], p['dy'], yawk(p), lambda k, i=i: UNSEEN[k][i])
    for t in ([] if a.chi_chuan else ['fold the cloth', 'do something', 'hello', 'fold the cloth diagonally']):
        for p in poses[:max(5, a.n // 3)]: run('2_lenh_la', t, p['dx'], p['dy'], yawk(p), lambda k, t=t: t)
    for p in ([] if a.chi_chuan else poses):
        yw = yawk(p); run('3_lenh_nguoc', 'lenh nguoc huong that', p['dx'], p['dy'], yw, lambda k: PHRASE[OPP[k]][0], cmd_yaw=yw + 180.0)
    if a.chi_chuan:
        bang_chuan(rows, a); return
    COLORS = {'trang': (1, 1, 1), 'den': (0.03, 0.03, 0.03), 'do': (0.9, 0.1, 0.1), 'xanh_la': (0.1, 0.8, 0.2), 'xanh_duong': (0.1, 0.2, 0.9), 'vang': (1, 0.9, 0.1),
              'xam': (0.5, 0.5, 0.5), 'giong_mau_ban': (0.70, 0.55, 0.40), 'mac_dinh': tuple(DEFAULT_RGB)}
    for nm, c in COLORS.items():
        for p in poses: run('4_mau_vai', nm, p['dx'], p['dy'], yawk(p), base_phr, rgb=np.array(c))
    for off in (0.03, 0.06, 0.10):
        for p in poses:
            th = rng.uniform(0, 2 * np.pi); run('5_ngoai_vung', 'lech %d cm' % round(off * 100), p['dx'] + off * np.cos(th), p['dy'] + off * np.sin(th), yawk(p), base_phr)
    for ex in (15.0, 30.0, 45.0):
        for p in poses:
            yw = yawk(p) + ex * rng.choice([-1, 1]); run('6_yaw_la', 'them %d do' % int(ex), p['dx'], p['dy'], yw, base_phr)
    for amp in (0.1, 0.25):
        for p in poses:
            dq = {s: rng.uniform(-amp, amp, size=HOME[s].shape) for s in 'lr'}
            run('7_tay_khac_tu_the', 'lech khop +-%.2f rad' % amp, p['dx'], p['dy'], yawk(p), base_phr, dq=dq)

    keys = ['group', 'detail', 'dx', 'dy', 'yaw', 'text', 'huong_hieu', 'bl_ok', 'canh_mm', 'bl_err', 'bl_fix_err', 'bl_luat_err', 'nn_err', 'bl_ms', 'nn_ms']
    with open(os.path.join(a.out, 'chi_tiet.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    agg = {}
    for r in rows: agg.setdefault((r['group'], r['detail']), []).append(r)
    def st(v):
        v = np.array([x for x in v if x == x], float)
        return ['', '', '', '', ''] if len(v) == 0 else ['%.1f' % v.mean(), '%.1f' % np.percentile(v, 95), '%.1f' % v.max(), '%.2f' % (v < 15).mean(), '%.2f' % (v < 40).mean()]
    out = [['nhom', 'chi_tiet', 'so_mau', 'bl_khong_tach_duoc_vai', 'canh_vai_do_duoc_TB_mm(that=300)', 'BASELINE_goc_TB_mm(huong cho truoc)', 'BL_p95', 'BL_max', 'BL_<15mm', 'BL_<40mm',
            'BL_khong_huong_dung_huong_%(luon tren->xuong)', 'BL_luat_tu_khoa_dung_huong_%(phu)',
            'BiFold_TB_mm', 'NN_p95', 'NN_max', 'NN_<15mm', 'NN_<40mm', 'bl_ms', 'nn_ms']]
    for (g, d), rs in sorted(agg.items()):
        bl = [r['bl_err'] if r['bl_ok'] else np.inf for r in rs]
        nn = [r.get('nn_err', np.nan) for r in rs]
        sb = st([x if np.isfinite(x) else 1e4 for x in bl])
        fx = [r['bl_fix_err'] < 40 if r['bl_ok'] else False for r in rs]; lt = [r['bl_luat_err'] < 40 if r['bl_ok'] else False for r in rs]
        out.append([g, d, len(rs), sum(1 for r in rs if not r['bl_ok']), '%.0f' % np.nanmean([r['canh_mm'] for r in rs]) if any(r['bl_ok'] for r in rs) else ''] + sb + ['%.0f' % (100 * np.mean(fx)), '%.0f' % (100 * np.mean(lt))] + st(nn)
                   + ['%.1f' % np.mean([r['bl_ms'] for r in rs]), '%.0f' % np.mean([r['nn_ms'] for r in rs]) if pred is not None else ''])
    with open(os.path.join(a.out, 'so_sanh.csv'), 'w', newline='', encoding='utf-8') as f: csv.writer(f).writerows(out)
    for o in out: print(' | '.join(str(x) for x in o))
    print('Da luu', a.out, '(baseline: tru nen + minAreaRect + luat tu khoa; BiFold:', a.model, ')')


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--selftest': selftest()
    else: main()
