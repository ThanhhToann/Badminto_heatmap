# TEAM_SPEC.md — Quy Ước Kỹ Thuật & Phân Công Nhóm 5 Người

> **Tài liệu dùng chung do TV1 (Leader) khởi tạo.** TV2, TV3, TV4, TV5 **CHỈ ĐỌC** file này và tuân thủ tuyệt đối hợp đồng giao tiếp + phân vùng file để tránh xung đột khi code song song.

---

## 1. Ràng Buộc Bắt Buộc Của Đề Bài

1. **Hạn nộp:** Trước `00:00 ngày 30/12/2026`.
2. **Phạm vi cố định của nhóm:**
   - **1 góc máy cố định:** Góc quay chính diện từ phía sau sân chuẩn broadcast BWF/Olympic (xem ảnh mẫu `assets/reference_camera_angle.jpg`, kích thước `1024x575`).
   - **1 VĐV mục tiêu:** Chỉ phát hiện & tạo heatmap cho **1 VĐV ở nửa sân gần góc quay (Near-court Player)** — bỏ qua VĐV sân xa, trọng tài chính, trọng tài biên, người nhặt cầu và khán giả.
3. **LUẬT CẤM TUYỆT ĐỐI:** **KHÔNG** sử dụng các thư viện phát hiện tư thế (pose estimation) có sẵn như **MediaPipe, OpenPose, MMPose, YOLO-Pose pre-trained...** Nhóm tự xây dựng & huấn luyện mô hình Stage 2 (`FootJumpNet`) để tìm tọa độ bàn chân và phân biệt trạng thái `nhảy / không nhảy`.
4. **Chống rò rỉ dữ liệu:** **KHÔNG** dùng video tập train để test hoặc quay demo.
5. **Heatmap Realtime:** Cập nhật đồng bộ thời gian thực theo khoảng thời gian `dt_sec`, thống kê trọn vẹn **10 phút (600 giây)**.
6. **Môi trường Python cục bộ hiện tại:** Python 3.13.9 đã cài sẵn `cv2` (5.0.0), `numpy` (2.5.4), `yaml`, `matplotlib`, `PIL`, `python-docx`. **Chưa cài `torch`, `scipy`, `ultralytics`** trên máy local — do đó mọi unit test cục bộ phải chạy được mà không lỗi thiếu `torch`/`scipy`/`ultralytics` (training chạy trên Google Colab/Kaggle GPU; inference hỗ trợ ONNX qua `cv2.dnn` + PyTorch optional + fallback).

---

## 2. Quy Ước Hệ Tọa Độ & 4 Góc Sân

- **Thứ tự 4 góc sân ngoài (doubles outer boundary) `corners_px` — shape `(4, 2)` float32, theo chiều kim đồng hồ:**
  - `0`: **TL (Top-Left)** — góc xa bên trái → `(0.0, 0.0)` m
  - `1`: **TR (Top-Right)** — góc xa bên phải → `(6.10, 0.0)` m
  - `2`: **BR (Bottom-Right)** — góc gần bên phải → `(6.10, 13.40)` m
  - `3`: **BL (Bottom-Left)** — góc gần bên trái → `(0.0, 13.40)` m
- **Đường lưới (Net):** `Y = 6.70` m.
- **Nửa sân gần (Near-court half):** `X ∈ [0.0, 6.10]` m, `Y ∈ [6.70, 13.40]` m.
- **Vùng Near-court ROI (đã mở rộng lề cho Stage 1):** `X ∈ [-0.80, 6.90]` m, `Y ∈ [6.50, 14.50]` m chiếu ngược sang ảnh gốc qua `homography_court_to_img`.

---

## 3. Phân Vùng File Độc Lập (Zero Write Collision)

| Thành viên | Files được quyền tạo / chỉnh sửa | Tuyệt đối KHÔNG sửa |
|---|---|---|
| **TV1 (Leader)** | `configs/court_config.yaml`, `src/__init__.py`, `src/interfaces.py`, `src/scene_filter.py`, `main.py`, `docs/TEAM_SPEC.md`, `README.md`, `requirements.txt`, `.gitignore`, `tests/test_tv1_scene_and_main.py` | Các file thuộc TV2, TV3, TV4, TV5 |
| **TV2** | `src/homography.py`, `src/court_detector.py`, `src/heatmap_engine.py`, `tests/test_tv2_court_heatmap.py`, `outputs/tv2_*.png` | Tất cả file ngoài danh sách bên trái |
| **TV3** | `src/player_tracker.py`, `scripts/extract_crops.py`, `tests/test_tv3_player_tracker.py`, `outputs/tv3_*.png` | Tất cả file ngoài danh sách bên trái |
| **TV4** | `src/foot_detector.py`, `scripts/annotate_crops.py`, `scripts/train_foot_jump.py`, `notebooks/train_foot_jump_colab.ipynb`, `tests/test_tv4_foot_detector.py`, `outputs/tv4_*.png` | Tất cả file ngoài danh sách bên trái |
| **TV5** | `src/jump_handler.py`, `scripts/evaluate.py`, `docs/BAO_CAO_CUOI_KY_DRAFT.md`, `scripts/export_report_docx.py`, `tests/test_tv5_jump_handler.py`, `outputs/tv5_*.png`, `outputs/Bao_cao_cuoi_ky_khung_Nhom5.docx` | Tất cả file ngoài danh sách bên trái |

---

## 4. Hợp Đồng Hàm & Class (`main.py` sẽ gọi trực tiếp)

Mọi kiểu dữ liệu import từ `src.interfaces`: `CourtCalibration`, `PlayerDetection`, `FootPrediction`, `CourtPositionSample`.

### TV2 — Court, Homography & Realtime Heatmap
- `src/homography.py`:
  - `build_calibration_from_corners(corners_px: np.ndarray, config: dict, method: str = "auto") -> CourtCalibration`
  - `project_point_to_court(uv_px: tuple[float, float], H: np.ndarray) -> tuple[float, float]`
  - `project_court_to_image(xy_m: tuple[float, float], H_inv: np.ndarray) -> tuple[float, float]`
  - `draw_court_2d(scale_px_per_m: int = 50) -> np.ndarray`
- `src/court_detector.py`:
  - `detect_court_corners_auto(frame_bgr: np.ndarray, config: dict) -> np.ndarray`
  - `select_court_corners_click(frame_bgr: np.ndarray) -> np.ndarray`
  - `calibrate_court(frame_bgr: np.ndarray, config: dict, mode: str = "auto", manual_corners: np.ndarray | None = None) -> CourtCalibration`
- `src/heatmap_engine.py`:
  - `class RealtimeHeatmapEngine(config: dict)`:
    - `update(sample: CourtPositionSample) -> None`
    - `render_heatmap_2d(current_xy_m: tuple[float, float] | None = None, is_jumping: bool = False) -> np.ndarray`
    - `render_side_by_side(annotated_frame: np.ndarray, current_xy_m: tuple[float, float] | None, is_jumping: bool, elapsed_sec: float, is_paused: bool, status_text: str = "") -> np.ndarray`
    - `get_zone_stats() -> dict`
    - `save_summary(output_dir: str) -> dict`

### TV3 — Stage 1 Near-court Player Tracker
- `src/player_tracker.py`:
  - `class NearCourtPlayerTracker(config: dict, backend: str = "auto")`:
    - `update(frame_bgr: np.ndarray, calibration: CourtCalibration) -> PlayerDetection | None`
    - `reset() -> None`
- `scripts/extract_crops.py`: CLI trích xuất ảnh crop VĐV sân gần từ video tập train.

### TV4 — Stage 2 Custom Foot & Jump Estimator (NO MediaPipe / Pre-built Pose!)
- `src/foot_detector.py`:
  - `class FootJumpDetector(weights_path: str | None = None, config: dict | None = None)`:
    - `predict(detection: PlayerDetection, frame_bgr: np.ndarray | None = None) -> FootPrediction`
- `scripts/annotate_crops.py`: Công cụ gán nhãn 1-click OpenCV (Chuột trái = `foot_ground`, Chuột phải = `foot_jump`).
- `scripts/train_foot_jump.py` & `notebooks/train_foot_jump_colab.ipynb`: Huấn luyện mạng `FootJumpNet` (PyTorch) và xuất `.pt` + `.onnx`.

### TV5 — Jump Handler, Evaluation & Report
- `src/jump_handler.py`:
  - `class JumpTrajectoryFilter(config: dict)`:
    - `update(timestamp_sec: float, raw_xy_m: tuple[float, float], foot_pred: FootPrediction) -> CourtPositionSample`
    - `reset() -> None`
- `scripts/evaluate.py`: Đánh giá định lượng & xuất đồ thị so sánh `outputs/tv5_jump_parallax_comparison.png`.
- `docs/BAO_CAO_CUOI_KY_DRAFT.md` & `scripts/export_report_docx.py`: Khung báo cáo ≤ 10 trang.
