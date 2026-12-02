# Thư mục `dean_yumi` (giữ tên cũ): động học, planner và mô hình MuJoCo của hai tay UR5e

| File | Nội dung |
|---|---|
| `make_ur_mjcf.py` | sinh `ur_dual.xml` và `ur_scene.xml` từ mô hình UR5e của MuJoCo Menagerie (`ur5e_menagerie.xml`, `ur_assets\`); vị trí chân đế ở biến `BASES` |
| `ur_kin.py` | lớp `URKin`: động học thuận (MuJoCo và tích các ma trận biến đổi), Jacobian, động học nghịch DLS 6 khớp, quỹ đạo bậc 5 và đường thẳng trong không gian làm việc; nhóm cấu hình "khuỷu lên – cổ tay xuống" (`SEED`, `in_family`) |
| `dualarm.py` | phối hợp hai tay: đồng bộ thời gian, giới hạn khớp/tốc độ, tránh va chạm hai tay và với bàn bằng mô hình capsule |
| `fold_task.py` | quy trình gấp vải trong MuJoCo: tìm điểm nắm từ trạng thái vải, lập kế hoạch nhiều bước, chạy mô phỏng, chấm sai số góc vải |
| `flag.png` | hoạ tiết cờ in lên vải (chỉ để nhìn) |

Chạy thử một lần gấp (không cần Simulink): `python fold_task.py --procedure half --no-view --no-flag`.
Mô hình YuMi cũ không còn trong bản này (xem bản `DoAn_vai_vuong_bifold_v17.zip`).
