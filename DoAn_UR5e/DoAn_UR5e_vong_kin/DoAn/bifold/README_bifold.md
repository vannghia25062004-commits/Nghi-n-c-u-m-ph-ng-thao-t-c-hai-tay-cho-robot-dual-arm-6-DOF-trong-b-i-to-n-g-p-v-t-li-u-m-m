# Mạng kiểu BiFold cho đề tài gấp vải hai tay UR5e

## Ý tưởng
BiFold (Barbany et al.) nhận ảnh vải + câu lệnh, dự đoán heatmap điểm kẹp và điểm thả cho hai tay. Ở đây làm bản nhỏ **tự huấn luyện**:

| | BiFold gốc | Bản trong đề tài |
|---|---|---|
| Đầu vào | ảnh + câu lệnh ngôn ngữ | ảnh camera trên bàn (160x120, RGB); không có ngôn ngữ (chỉ gấp đôi) |
| Mạng | SigLIP + Transformer đa phương thức + giải mã tích chập | encoder-decoder tích chập (U-Net nhỏ, 0,48 triệu tham số, thêm kênh toạ độ) |
| Đầu ra | heatmap pick/place cho 2 tay | 4 heatmap: pick trái, pick phải, place trái, place phải |
| Dữ liệu | VR-Folding (thật + mô phỏng) | 2000 ảnh sinh trong MuJoCo (tư thế vải ngẫu nhiên trong vùng RL, màu vải ngẫu nhiên) |

Đầu ra của mạng được nối vào planner + IK sẵn có: từ 2 điểm kẹp (và 2 điểm thả) suy ra khung vải (tâm, góc xoay), đưa cho `fold_task` thay cho khung vải lấy từ 81 đỉnh thật.

## File
- `bifold_common.py` camera, đặt vải theo tư thế, nhãn pick/place, đổi pixel <-> toạ độ bàn
- `gen_data.py` sinh dữ liệu (ảnh + nhãn)
- `bifold_net.py`, `train_bifold.py` mạng và huấn luyện (PyTorch, chạy được trên CPU, ~30 phút/30 epoch)
- `closed_loop.py` vòng kín: ảnh -> mạng -> planner -> gấp -> chấm điểm
- `ket_qua/` mô hình đã huấn luyện (`bifold_net.pt`), số liệu và hình

## Cách chạy (cần `pip install torch opencv-python mujoco`, thư mục `rl_gapvai` và `dean_yumi` như cũ, đặt `YUMI_DIR`)
```
python gen_data.py --n 1000 --seed 11 --out tr_a.npz        # lặp với seed khác để có thêm dữ liệu; va_*.npz làm kiểm định
python train_bifold.py --train tr_a.npz tr_b.npz --val va_a.npz va_b.npz --epochs 30 --out bifold_out
python closed_loop.py --mode net --n 10 --seed 77 --model ket_qua/bifold_net.pt --out cl_net.csv
python closed_loop.py --mode gt  --n 10 --seed 77 --out cl_gt.csv      # so sánh: planner dùng vải thật
```

## Kết quả (bản YuMi cũ; số liệu bản UR5e xem `THAY_DOI_UR5e.md` ở thư mục gốc)
- Kiểm định (300 ảnh chưa thấy): sai số điểm kẹp/thả trung bình **1,1 mm**, trung vị 1,1 mm, 95% dưới 2,1 mm (1 pixel ảnh ~ 7,2 mm, dùng nội suy dưới pixel).
- Vòng kín, 10 tư thế vải: mạng đọc từ ảnh **9/10 đạt**, planner dùng vải thật **9/10 đạt**; tư thế còn lại (số 6) lỗi IK ở tư thế sẵn sàng với cả hai, không liên quan đến thị giác.
- Sai số góc lớn nhất sau gấp (9 tư thế): mạng 17,3 mm, vải thật 15,2 mm (ngưỡng đạt 40 mm).

## Hạn chế cần nói rõ
1. Dữ liệu và kiểm tra đều trong mô phỏng, vải phẳng, một cảnh bàn; chưa có vải nhăn, ánh sáng khác, camera lệch. Sai số 1 mm phản ánh bài toán sạch, không phải ngoài đời.
2. Trong dữ liệu huấn luyện hai tay ở một tư thế chờ cố định, trong vòng kín tư thế chờ thay đổi theo vải nên sai số điểm kẹp có tư thế lên tới 22 mm (chủ yếu khi dy âm lớn). Vẫn đạt vì ngưỡng 40 mm; cách sửa là sinh dữ liệu với đúng tư thế chờ của tay.
3. `closed_loop.py` tính tư thế chờ của tay bằng khung vải thật (hàm `reset` của `fold_task`); chỉ phần lập kế hoạch gấp dùng khung do mạng ước lượng.
4. Điểm thả do mạng dự đoán chỉ dùng để tinh chỉnh hướng; planner tự tính điểm thả từ khung vải.
