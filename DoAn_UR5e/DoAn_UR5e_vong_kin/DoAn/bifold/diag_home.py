"""Kiem tra RIENG phan nhin (khong gap), giong diag_sig.py nhung hai tay o DUNG tu the cho co dinh ma camera_server dung (nominal_home),
   va in them sai so trung binh rieng cho DIEM KEP va DIEM THA.   python diag_home.py --model ket_qua\\bifold_sig.pt --n 20 --out diag_home_out
   --alltext: thu ca 4 huong gap (vai xoay them 90*k do), moi huong n/4 tu the."""
import argparse, os, numpy as np, cv2
from bifold_common import *
from bifold_load import load_model
from fold_task import FoldTask, TaskParams
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='ket_qua/bifold_sig.pt'); ap.add_argument('--n', type=int, default=20); ap.add_argument('--seed', type=int, default=77)
ap.add_argument('--alltext', action='store_true'); ap.add_argument('--out', default='diag_home_out'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
pred = load_model(a.model); rng = np.random.default_rng(a.seed); poses = [G.sample_pose_in(rng, G.TARGET_RANGE) for _ in range(a.n)]
_P0 = TaskParams(cloth_yaw_deg=-4.0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); _P0.cloth_x += 0.03 + (G.BASE_X0 - G.FT_X0)
HOME = nominal_home(_P0)                 # cung ham voi camera_server.nominal_home() va gen_data.py --home
P = TaskParams(cloth_yaw_deg=0, flag=False, **{k: float(v) for k, v in G.RLMEAN.items()}); P.cloth_x += G.BASE_X0 - G.FT_X0
task = FoldTask(P); cam = Cam(task); bad = 0; E = []
for i, p in enumerate(poses):
    k = (i % 4) if a.alltext else 0; yawk = p['yaw'] + 90.0 * k
    set_cloth(task, G.BASE_X0 + p['dx'], p['dy'], yawk)
    for s in 'lr': task.d.qpos[task.K.qadr[s]] = HOME[s]
    mujoco.mj_forward(task.m, task.d); img = cam.render()
    Lg = labels_world(G.BASE_X0 + p['dx'], p['dy'], yawk); XY = np.array([Lg['pick_l'], Lg['pick_r'], Lg['place_l'], Lg['place_r']]); uvg = cam.proj(np.c_[XY, np.full(4, Z_CLOTH)])
    text = phrase_from_uv(uvg, 0); uv = pred.predict(img, text); xy = np.c_[uv, np.ones(4)] @ pred.A; err = 1000 * np.linalg.norm(xy - XY, axis=1); E.append(err)
    flag = err.max() > 40; bad += flag
    print(i, 'huong k=%d' % k, 'dx %.3f dy %.3f yaw %.1f' % (p['dx'], p['dy'], p['yaw']), 'sai so [kep_L kep_R tha_L tha_R] mm:', np.round(err, 1), 'XAU' if flag else 'ok', flush=True)
    if flag:
        im = cv2.cvtColor(cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
        for j in range(4):
            cv2.circle(im, (int(uvg[j, 0] * 4), int(uvg[j, 1] * 4)), 10, (0, 255, 0), 2); cv2.circle(im, (int(uv[j, 0] * 4), int(uv[j, 1] * 4)), 10, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(a.out, 'xau_%02d.png' % i), im)
E = np.array(E)
print('TONG KET: sai (>40 mm) %d/%d | diem KEP TB %.1f mm, max %.1f | diem THA TB %.1f mm, max %.1f' % (bad, a.n, E[:, :2].mean(), E[:, :2].max(), E[:, 2:].mean(), E[:, 2:].max()))
