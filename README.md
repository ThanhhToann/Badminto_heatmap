# Badminton Realtime Heatmap — Nhóm 5 Sinh Viên

Hệ thống tạo **Heatmap vùng hoạt động thời gian thực (Realtime)** trong **10 phút** cho **1 vận động viên cầu lông ở nửa sân gần góc quay**, sử dụng góc máy chính diện chuẩn từ phía sau sân (không dùng thư viện phát hiện tư thế có sẵn như MediaPipe/OpenPose/YOLO-Pose).

## Kiến Trúc Hệ Thống (Two-Stage Pipeline)

1. **Định vị 4 góc sân (`Auto` OpenCV + `Click` thủ công)** → Tính ma trận Homography $H$ ánh xạ sang sân 2D chuẩn BWF (`6.1m x 13.4m`).
2. **Bộ lọc cảnh quay (`SceneFilter`)** → Tự động tạm dừng (`PAUSED`) khi gặp cảnh quay chậm (replay), cận cảnh hoặc nghỉ giữa hiệp.
3. **Stage 1 (`NearCourtPlayerTracker`)** → Phát hiện & theo dõi duy nhất **1 VĐV ở nửa sân gần** (lọc bỏ trọng tài, khán giả và VĐV sân xa).
4. **Stage 2 (`FootJumpNet` — Tự huấn luyện)** → Xác định tọa độ bàn chân `(u, v)` và phân loại trạng thái **Nhảy (`JUMP`) / Chạm đất (`GROUND`)**.
5. **Xử lý nhảy (`JumpTrajectoryFilter`)** → Triệt tiêu sai số thị sai (parallax) khi VĐV bật nhảy ($z > 0$) và làm mượt quỹ đạo.
6. **Realtime Heatmap Engine** → Tích lũy Gaussian có trọng số theo `delta-t` và hiển thị Side-by-Side đồng bộ thời gian thực.

## Phân Công Thành Viên

| Thành viên | Họ và tên | MSSV | GitHub | Phụ trách chính |
|---|---|---|---|---|
| **TV1 (Leader)** | *(Điền tên)* | *(MSSV)* | `@...` | Điều phối, `scene_filter.py`, `main.py`, Tích hợp & Video Demo |
| **TV2** | *(Điền tên)* | *(MSSV)* | `@...` | `court_detector.py`, `homography.py`, `heatmap_engine.py` |
| **TV3** | *(Điền tên)* | *(MSSV)* | `@...` | `player_tracker.py` (Stage 1), `extract_crops.py` |
| **TV4** | *(Điền tên)* | *(MSSV)* | `@...` | `foot_detector.py` (Stage 2), `annotate_crops.py`, `train_foot_jump.py`, Notebook Colab |
| **TV5** | *(Điền tên)* | *(MSSV)* | `@...` | `jump_handler.py`, `evaluate.py`, Báo cáo cuối kỳ (≤ 10 trang) |

## Cài Đặt & Chạy Thử

```bash
pip install -r requirements.txt

# Chạy kiểm thử nhanh trên ảnh mẫu
python main.py --synthetic-demo --headless

# Chạy chính thức trên video test độc lập 10 phút
python main.py --video data/test_videos/match_test.mp4 --court-mode auto --duration 600 --weights models/foot_jump_v2.onnx
```

## Liên Kết Nộp Bài
- **Notebook huấn luyện (Colab/Kaggle):** *(Cập nhật sau khi train Stage 2)*
- **Video Demo (< 2 phút):** *(Cập nhật link YouTube/Repo)*
