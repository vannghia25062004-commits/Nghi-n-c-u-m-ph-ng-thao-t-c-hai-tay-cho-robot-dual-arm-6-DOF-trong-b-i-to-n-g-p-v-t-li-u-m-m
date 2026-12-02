"""Thong ke: trong N lan chay (vung dat vai dx +-0.05 m, dy +-0.10 m, yaw +-10 do, 4 huong gap, chi cau lenh da hoc), bao nhieu lan
BiFold dat diem tha lech > 3 cm nen repair_uv phai dat lai. In bang tong hop o cuoi, ket qua tung lan o thong_ke_sua\\thong_ke.csv (cot yaw la goc nghieng that, khong cong 90*k).
Chay trong thu muc bifold:   python thong_ke_sua_diem_tha.py --model ket_qua\\bifold_sig.pt --n 80 --out thong_ke_sua"""
import argparse, os, csv, numpy as np
from bifold_common import *
from bifold_load import load_model
from fold_task import FoldTask, TaskParams

ap = argparse.ArgumentParser(); ap.add_argument('--model', default='ket_qua/bifold_sig.pt'); ap.add_argument('--n', type=int, default=80)
ap.add_argument('--seed', type=int, default=7); ap.add_argument('--them_goc', action='store_true', help='them 32 tu the o goc vung'); ap.add_argument('--them_cau_la', action='store_true', help='them cau chua hoc + cau vo nghia (mac dinh: CHI cau da hoc)'); ap.add_argument('--out', default='thong_ke_sua'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
pred = load_model(a.model); rng = np.random.default_rng(a.seed)
_P0 = TaskParams(cloth_yaw_deg=-4.0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); _P0.cloth_x += 0.03 + (G.BASE_X0 - G.FT_X0)
HOME = nominal_home(_P0)
P = TaskParams(cloth_yaw_deg=0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); P.cloth_x += G.BASE_X0 - G.FT_X0
task = FoldTask(P); cam = Cam(task); m = task.m
UNSEEN = {'up': ['pull the lower edge of the cloth up to the upper edge', 'please fold it so the bottom meets the top', 'flip the near half of the towel over upward'],
          'down': ['pull the upper edge of the cloth down to the lower edge', 'please fold it so the top meets the bottom', 'flip the far half of the towel over downward'],
          'right': ['pull the left side of the cloth across to the right side', 'please fold it so the left meets the right', 'flip the left half of the towel over to the right'],
          'left': ['pull the right side of the cloth across to the left side', 'please fold it so the right meets the left', 'flip the right half of the towel over to the left']}
NONSENSE = ['fold the cloth', 'do something', 'hello', 'fold the cloth diagonally']


def repair_dev(uv, A, tol=0.03):          # giong het camera_server.repair_uv (chi lay do lech va co sua)
    xy = np.c_[uv, np.ones(4)] @ A
    cx, cy, yaw = pose_from_picks(xy[0], xy[1]); L = labels_world(cx, cy, yaw)
    exp = np.array([xy[0], xy[1], L['place_l'], L['place_r']])
    dev = float(max(np.linalg.norm(xy[2] - exp[2]), np.linalg.norm(xy[3] - exp[3])))
    return dev > tol, dev


def nghieng(yaw): return yaw - 90.0 * round(yaw / 90.0)      # do nghieng that cua vai, trong +-10 do (bo phan 90*k)


def key_of(uv):
    t = phrase_from_uv(uv, 0)
    for k, v in PHRASE.items():
        if t in v: return k


cases = []
for i in range(a.n):
    p = G.sample_pose_in(rng, G.TARGET_RANGE); cases.append(('ngau_nhien', p['dx'], p['dy'], p['yaw'] + 90.0 * int(rng.integers(4))))
for dx in ((-0.05, 0.05) if a.them_goc else ()):
    for dy in (-0.10, 0.10):
        for yw in (-10.0, 10.0):
            for k in range(4): cases.append(('goc_vung', dx, dy, yw + 90.0 * k))
rows = []
for ci, (src, dx, dy, yaw) in enumerate(cases):
    set_cloth(task, G.BASE_X0 + dx, dy, yaw)
    for s_ in 'lr': task.d.qpos[task.K.qadr[s_]] = HOME[s_]
    mujoco.mj_forward(m, task.d); img = cam.render()
    L = labels_world(G.BASE_X0 + dx, dy, yaw); XY = np.array([L['pick_l'], L['pick_r'], L['place_l'], L['place_r']])
    uvg = cam.proj(np.c_[XY, np.full(4, Z_CLOTH)]); key = key_of(uvg)
    groups = [('cau_da_hoc', PHRASE[key][int(rng.integers(4))])]
    if a.them_cau_la and src == 'ngau_nhien': groups += [('cau_moi', UNSEEN[key][int(rng.integers(3))]), ('cau_vo_nghia', NONSENSE[int(rng.integers(4))])]
    for grp, text in groups:
        uv = pred.predict(img, text); fixed, dev = repair_dev(uv, pred.A)
        xy = np.c_[uv, np.ones(4)] @ pred.A
        rows.append(dict(lan=ci, nguon=src, nhom=grp, dx=round(dx, 3), dy=round(dy, 3), yaw=round(nghieng(yaw), 1), huong_that=key, text=text, dev_mm=1000 * dev, sua=int(fixed),
                         sai_so_diem_mm=1000 * np.linalg.norm(xy - XY, axis=1).max()))
    if (ci + 1) % 20 == 0: print('da xong %d/%d tu the' % (ci + 1, len(cases)), flush=True)

with open(os.path.join(a.out, 'thong_ke.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)

HUONG = {'up': 'gap len', 'down': 'gap xuong', 'left': 'gap sang trai', 'right': 'gap sang phai'}
def tong_hop(r):
    d = np.array([x['dev_mm'] for x in r]); n = len(r); sua = sum(x['sua'] for x in r)
    return dict(n=n, sua=sua, dm=d.mean(), dx=d.max(), dat=100.0 * (n - sua) / n)
def hang(ten, t): print('  %-22s %6d %10d %9.1f %10.1f %10.0f%%' % (ten, t['n'], t['sua'], t['dm'], t['dx'], t['dat']))
rn = [x for x in rows if x['nguon'] == 'ngau_nhien' and x['nhom'] == 'cau_da_hoc']; rg = [x for x in rows if x['nguon'] == 'goc_vung' and x['nhom'] == 'cau_da_hoc']
t = tong_hop(rn); w = max(rn, key=lambda x: x['dev_mm'])
print('\n' + '=' * 68)
print('  KET QUA %d LAN CHAY - KIEM TRA DIEM THA LECH QUA 3 CM' % t['n'])
print('  Vung dat vai: dx +-0.05 m,  dy +-0.10 m,  yaw +-10 do')
print('=' * 68)
print('  %-22s %6s %10s %9s %10s %11s' % ('', 'So lan', 'Phai sua', 'Lech TB', 'Lech lon', 'Ti le dat'))
print('  %-22s %6s %10s %9s %10s %11s' % ('', '', '(>30 mm)', '(mm)', 'nhat (mm)', ''))
print('-' * 68)
hang('Tat ca', t)
for k in ('up', 'down', 'left', 'right'):
    r = [x for x in rn if x['huong_that'] == k]
    if r: hang(HUONG[k].capitalize(), tong_hop(r))
if rg:
    print('-' * 68); hang('Goc vung, dx=+0.05', tong_hop([x for x in rg if x['dx'] > 0])); hang('Goc vung, dx=-0.05', tong_hop([x for x in rg if x['dx'] < 0]))
print('-' * 68)
print('  Lan lech nhat: dx=%+.3f m, dy=%+.3f m, yaw=%+.1f do (%s) -> %.1f mm' % (w['dx'], w['dy'], nghieng(w['yaw']), HUONG[w['huong_that']], w['dev_mm']))
print('=' * 68)
