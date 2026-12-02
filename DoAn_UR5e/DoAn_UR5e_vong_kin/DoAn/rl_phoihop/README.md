# RL phoi hop hai tay + tranh va cham (thay phan luat viet tay)
Chay (trong thu muc nay, can numpy + mujoco): python eval_all.py   (danh gia luat vs RL tren 20 tu the chua tung huan luyen)
Huan luyen lai: python ppo_phoihop.py --iters 200 --seed 0 --out models/ppo_s0.npz
Hanh dong RL: toc do tien moi tay + do lech ngang dy, do nang dz cua TCP; luat cu: chung s(t), d_safe.
Kich ban: fwd (gap doi that), narrow (hai tay bi ep sat giua ban, khe 3-8 cm).

Ban nay: chinh sach KHONG nhan do ho/capsule (obs 24 chieu: pha, vi tri TCP so voi duong tham chieu, vi tri tuong doi hai tay). Capsule chi dung de tinh thuong/phat khi huan luyen va de danh gia.
Sinh ke hoach: python export_plan.py --model models/ppo_s0.npz --ref 61 --scenario fwd --out plan_rl_s0  (ra .npy + .csv: t,ql,qr,pl,pr,gl,gr, dt=0.02 s)

Phien ban 3 (khuyen dung ppo_s0): them phat do lech khi hai tay da an toan + phat lech pha + nguong kep/tha 6 mm. Vai that (13 tu the): sai so L/R 4.0/4.3 mm (cu 4.1/3.8), T 12.6 s (cu 15.1), khe ho 174 mm. ppo_s1 con va cham 15% o kich ban hep - khong dung. Xem cloth_check_v2.json.
