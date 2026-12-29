# BÁO CÁO ĐỒ ÁN CUỐI KỲ: TẠO HEATMAP VÙNG HOẠT ĐỘNG THỜI GIAN THỰC CHO VẬN ĐỘNG VIÊN CẦU LÔNG (10 PHÚT)

**Môn học:** Nhập môn Thị giác Máy tính / Xử lý Ảnh & Video  
**Nhóm thực hiện:** Nhóm 5 (5 thành viên)  
**Ngày hoàn thành:** Trước 00:00 ngày 30/12/2026

---

## 1. Thông Tin Nhóm & Liên Kết Nộp Bài Bắt Buộc

### 1.1. Danh sách 5 thành viên nhóm

| STT | Vai trò | Họ và tên | MSSV | Tài khoản GitHub | Phụ trách kỹ thuật chính |
|---|---|---|---|---|---|
| 1 | **TV1 (Leader, đại diện nộp)** | **Đoàn Thanh Toàn** | `25134107` | `@ThanhhToann` | Điều phối nhóm, `scene_filter.py`, `main.py`, Tích hợp & Video Demo |
| 2 | **TV2** | **Nguyễn Công Tuấn Tiên** | `25134105` | *(Thành viên nhóm)* | `court_detector.py`, `homography.py`, `heatmap_engine.py`, gán nhãn |
| 3 | **TV3** | **Nguyễn Phú Thịnh** | `25134104` | *(Thành viên nhóm)* | `player_tracker.py` (Stage 1), `scripts/extract_crops.py`, gán nhãn |
| 4 | **TV4** | **Phạm Hữu Thiện** | `25134103` | *(Thành viên nhóm)* | `foot_detector.py` (Stage 2 `FootJumpNet`), gán nhãn & huấn luyện Colab |
| 5 | **TV5** | **Nguyễn Phạm Hồng Phúc** | `25134082` | *(Thành viên nhóm)* | `jump_handler.py`, `scripts/evaluate.py`, Báo cáo cuối kỳ (≤ 10 trang) |

### 1.2. Ba liên kết bắt buộc khi nộp bài

1. **GitHub Repository (Mã nguồn + Trọng số mô hình đã train `.pt` / `.onnx`):** https://github.com/ThanhhToann/Badminto_heatmap
2. **Notebook huấn luyện Stage 2 (`FootJumpNet` trên Google Colab GPU):** https://colab.research.google.com/drive/18Lj_Pod19Dytd5QKXwj4TJfdHJg2O57G?usp=sharing
3. **Video Demo kết quả chạy thực tế (< 2 phút, Side-by-Side Realtime — 1 phút 35 giây):** https://github.com/ThanhhToann/Badminto_heatmap/blob/main/outputs/video_demo_under_2min.mp4

---

## 2. Đặt Vấn Đề & Phạm Vi Bài Toán

Trong thi đấu cầu lông chuyên nghiệp, thống kê vùng di chuyển (Heatmap) trong thời gian dài (10 phút = 600 giây) giúp huấn luyện viên đánh giá chiến thuật bao sân, thói quen di chuyển lên lưới hay lùi cuối sân của vận động viên (VĐV). Tuy nhiên, video truyền hình chuẩn BWF/Olympic thường quay từ phía sau sân theo góc nghiêng phối cảnh (không vuông góc từ trên xuống), khiến tọa độ pixel trên ảnh không tỷ lệ tuyến tính với khoảng cách thực tế (mét) trên sân.

Để đảm bảo tính khả thi, độ ổn định cao và đi sâu vào bản chất thuật toán trong phạm vi bài tập cuối kỳ, nhóm xác định rõ **4 ràng buộc cốt lõi**:
- **Phạm vi 1 góc máy cố định:** Chỉ xử lý góc quay chính diện từ phía sau sân chuẩn broadcast (`assets/reference_camera_angle.jpg`, độ phân giải `1024x575`).
- **Phạm vi 1 VĐV mục tiêu (Near-court Player):** Chỉ theo dõi và lập heatmap cho **1 VĐV ở nửa sân gần góc quay** ($X \in [0.0, 6.10]\text{ m}$, $Y \in [6.70, 13.40]\text{ m}$), chủ động loại bỏ VĐV sân xa, trọng tài chính, trọng tài biên, người nhặt cầu và khán giả.
- **Tuyệt đối KHÔNG dùng thư viện pose có sẵn:** Cấm hoàn toàn MediaPipe, OpenPose, MMPose, YOLO-Pose pre-trained. Nhóm tự thu thập crop, gán nhãn và huấn luyện mô hình Stage 2 (`FootJumpNet`) để tìm tọa độ bàn chân và phân biệt trạng thái `JUMP / GROUND`.
- **Chống rò rỉ dữ liệu (No Data Leakage):** Tập video dùng để cắt crop huấn luyện `FootJumpNet` được tách biệt hoàn toàn với video trận đấu 10 phút dùng để đánh giá và quay demo.

---

## 3. Kiến Trúc Tổng Thể & Phân Tích 6 Vấn Đề Kỹ Thuật

![Sơ đồ luồng hệ thống Two-Stage Realtime Pipeline](assets/flowchart_pipeline.png)

Hệ thống được thiết kế theo kiến trúc **Two-Stage Realtime Pipeline** (minh họa ở sơ đồ trên), giải quyết đồng thời **6 vấn đề kỹ thuật** trọng tâm sau:

### Vấn đề 1: Định vị 4 góc sân & Khử biến dạng phối cảnh (Homography)
- **Thách thức:** Góc quay phía sau sân tạo ra hiệu ứng phối cảnh hình thang (vạch biên gần lưới hẹp hơn nhiều so với đường biên cuối sân). Các đường vạch trắng đôi khi bị VĐV che khuất hoặc phản quang đèn sân.
- **Giải pháp:** Kết hợp tự động (`auto`: lọc màu xanh nền sân HSV `[32,40,40]..[92,255,255]`, tách vạch trắng và tìm giao điểm bằng Hough Lines) với cơ chế dự phòng tương tác (`click`: người dùng chọn đúng 4 góc sân ngoài theo thứ tự `TL → TR → BR → BL`). Từ 4 cặp điểm chuẩn sân đôi BWF (`6.10m x 13.40m`), ma trận Homography $H$ ánh xạ mọi tọa độ chân $(u, v)$ về sân 2D chuẩn.

### Vấn đề 2: Lọc cảnh quay nhiễu ngoài góc máy chính (`SceneFilter`)
- **Thách thức:** Một video trận đấu 10 phút luôn xen kẽ các đoạn quay chậm (replay), góc máy cận cảnh ăn mừng, chuyển cảnh tối đen hoặc thời gian nghỉ đổi sân. Nếu vẫn đưa các khung hình này vào pipeline, heatmap sẽ tích lũy vị trí sai lệch.
- **Giải pháp:** `SceneFilter` kiểm tra từng frame dựa trên tỷ lệ diện tích màu xanh sân (`min_green_ratio >= 0.35`) và tương quan histogram không gian màu so với frame chuẩn đã hiệu chuẩn (`min_hist_correlation >= 0.55`). Khi phát hiện frame nhiễu hoặc chuyển cảnh đen, hệ thống chuyển trạng thái sang `PAUSED`, không cập nhật heatmap nhưng vẫn giữ đồng bộ thời gian thực.

### Vấn đề 3: Phát hiện & Theo dõi duy nhất 1 VĐV nửa sân gần (Stage 1)
- **Thách thức:** Trên khung hình toàn sân có ít nhất 2 VĐV (sân gần + sân xa), trọng tài ghế cao bên phải, trọng tài biên và nhân viên nhặt cầu xung quanh.
- **Giải pháp:** Chiếu ngược vùng mở rộng nửa sân gần (`near_court_roi`: $X \in [-0.80, 6.90]\text{ m}$, $Y \in [6.50, 14.50]\text{ m}$) sang tọa độ ảnh thông qua $H^{-1}$ để tạo đa giác lọc ROI. `NearCourtPlayerTracker` chỉ giữ lại 1 bounding box VĐV có tâm đáy nằm trong ROI, thỏa mãn tỷ lệ diện tích (`0.0025..0.18`) và tỷ lệ khung hình (`0.9..4.0`), đồng thời làm mượt bbox bằng EMA (`ema_alpha = 0.6`).

### Vấn đề 4: Tự xây dựng mô hình Stage 2 xác định bàn chân & Trạng thái nhảy (`FootJumpNet`)
- **Thách thức:** Do quy định cấm sử dụng MediaPipe hoặc mô hình pose estimation có sẵn, việc xác định chính xác điểm tiếp đất của bàn chân (không phải đáy bounding box, vốn dễ sai khi VĐV xoạc chân hoặc đánh cầu vung tay) là bài toán bắt buộc phải tự giải.
- **Giải pháp:** Trích xuất ảnh crop VĐV từ các video huấn luyện tách biệt (`extract_crops.py`), chuẩn hóa kích thước `128x256` và gán nhãn thủ công 1-click (`foot_ground` / `foot_jump`). Kiến trúc `FootJumpNet` tự huấn luyện gồm 2 đầu ra song song: (1) hồi quy tọa độ tương đối bàn chân $(x_{rel}, y_{rel}) \in [0, 1]^2$ bên trong crop, và (2) phân loại nhị phân xác suất bật nhảy $P(\text{jump}) \ge 0.50$. Trọng số được xuất sang định dạng ONNX để chạy thời gian thực qua `cv2.dnn` trên CPU.

### Vấn đề 5: Sai số thị sai (Parallax) khi nhảy & Nhiễu tốc độ ngoại lai (`JumpTrajectoryFilter`)
- **Thách thức:** Phép biến đổi Homography $H$ chỉ đúng khi bàn chân nằm trên mặt phẳng sân $Z = 0$. Khi VĐV bật nhảy đập cầu ($z > 0$), phép chiếu tia nhìn xuyên qua đôi chân nâng cao cắt mặt sân $Z = 0$ tại một điểm **bị giật lùi giả tạo về phía lưới / cuối sân** (sai số có thể đạt 1.0–1.8 mét). Ngoài ra, sai số định vị nhất thời của Stage 1/2 có thể tạo gai tọa độ phi vật lý.
- **Giải pháp:** Bộ lọc `JumpTrajectoryFilter` triển khai 4 tầng bảo vệ:
  1. **Neo vị trí cất nhảy (Take-off Anchor):** Khi `is_jumping == True`, khóa tọa độ lọc tại vị trí mặt đất ngay trước lúc giậm nhảy.
  2. **Giới hạn thời gian nhảy (`max_jump_duration_sec = 0.85s`):** Tự động giải phóng neo nếu trạng thái nhảy kéo dài bất thường do nhiễu phân loại của Stage 2.
  3. **Nội suy khi hạ cánh (Landing Interpolation):** Khi chuyển từ `JUMP → GROUND`, kiểm tra tính hợp lệ vận tốc theo thời gian bay và nội suy mượt về điểm tiếp đất.
  4. **Cổng tốc độ (`max_speed_mps = 11.0 m/s`) & Làm mượt EMA (`alpha = 0.35`):** Loại bỏ outlier dịch chuyển phi vật lý (`accepted_for_heatmap = False`) và làm mượt quỹ đạo chạy bộ.

### Vấn đề 6: Tích lũy Heatmap thời gian thực 10 phút & Đồng bộ hiển thị
- **Thách thức:** Nếu cộng dồn số frame đơn thuần, heatmap sẽ bị phụ thuộc vào tốc độ FPS biến thiên của video hoặc CPU. Yêu cầu đề bài đòi hỏi tích lũy chính xác theo thời gian thực trong trọn vẹn 10 phút (600 giây).
- **Giải pháp:** Mỗi mẫu `CourtPositionSample` ghi nhận chính xác khoảng thời gian `dt_sec` giữa hai frame liên tiếp. `RealtimeHeatmapEngine` cộng trọng số `dt_sec` với nhân Gaussian (`sigma = 0.28m`) lên lưới sân 2D (`scale = 50 px/m`), cắt ngưỡng phân vị `98.5%` để tránh điểm nóng bão hòa, và hiển thị giao diện **Side-by-Side** gồm video gốc có khung chú thích, bản đồ nhiệt 2D và đồng hồ đếm thời gian `00:00 → 10:00`.

---

## 4. Cơ Sở Toán Học: Homography & Sai Số Độ Cao Khi Nhảy

### 4.1. Phép biến đổi phối cảnh Homography 2D–2D

Giả sử mặt sân cầu lông nằm trên mặt phẳng $Z = 0$. Mối quan hệ giữa điểm ảnh $\mathbf{p}_{img} = [u, v, 1]^T$ và điểm tọa độ thực trên mặt sân $\mathbf{p}_{court} = [X, Y, 1]^T$ (đơn vị mét) được biểu diễn qua ma trận đồng nhất $H \in \mathbb{R}^{3\times 3}$ có 8 bậc tự do:

$$s \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

Từ đó, tọa độ mét $(X, Y)$ thu được bằng phép chia chuẩn hóa tọa độ đồng nhất:

$$X = \frac{h_{11}u + h_{12}v + h_{13}}{h_{31}u + h_{32}v + h_{33}}, \qquad Y = \frac{h_{21}u + h_{22}v + h_{23}}{h_{31}u + h_{32}v + h_{33}}$$

Với 4 điểm góc sân ngoài theo chuẩn BWF lần lượt là $\text{TL}(0, 0)$, $\text{TR}(6.10, 0)$, $\text{BR}(6.10, 13.40)$, $\text{BL}(0, 13.40)$, mỗi cặp điểm cung cấp 2 phương trình tuyến tính, đủ 8 phương trình để giải duy nhất ma trận $H$ bằng thuật toán Direct Linear Transform (DLT).

### 4.2. Mô hình hình học sai số thị sai (Parallax) khi VĐV bật nhảy ($z > 0$)

Đặt tâm quang học camera ở độ cao $Z_c$ và vị trí $(X_c, Y_c)$ phía sau đường biên cuối sân gần ($Y_c > 13.40\text{ m}$). Khi bàn chân VĐV ở trên không tại tọa độ 3D $(X, Y, z)$ với $0 < z < Z_c$, tia sáng từ camera đi qua bàn chân cắt mặt phẳng sân $Z = 0$ tại điểm chiếu giả $(X_{raw}, Y_{raw}, 0)$ thỏa mãn phương trình tham số đường thẳng:

$$\frac{X_{raw} - X_c}{X - X_c} = \frac{Y_{raw} - Y_c}{Y - Y_c} = \frac{0 - Z_c}{z - Z_c} = \frac{Z_c}{Z_c - z}$$

Suy ra **sai số thị sai** $(\Delta X, \Delta Y)$ do phép chiếu Homography gây ra:

$$\Delta X = X_{raw} - X = \frac{z}{Z_c - z}(X - X_c), \qquad \Delta Y = Y_{raw} - Y = \frac{z}{Z_c - z}(Y - Y_c)$$

Vì camera đặt phía sau sân ($Y_c \approx 22.5\text{ m} > Y$), ta luôn có $Y - Y_c < 0$, kéo theo $\Delta Y < 0$. Nghĩa là khi VĐV bật nhảy cao $z \approx 0.65\text{ m}$ với $Z_c \approx 6.8\text{ m}$ tại vị trí $Y = 11.4\text{ m}$, điểm chiếu Homography bị **đẩy lùi giả tạo về phía lưới** một đoạn:

$$\Delta Y = \frac{0.65}{6.8 - 0.65}(11.4 - 22.5) \approx -1.17\text{ m}$$

### 4.3. Thuật toán khử nhảy, chặn outlier tốc độ và làm mượt EMA (`JumpTrajectoryFilter`)

Tại thời điểm $t_k$ với bước thời gian $\Delta t_k = \max(0, t_k - t_{k-1})$:
1. **Khi nhảy (`is_jumping = True`):** Nếu $t_k - t_{takeoff} \le 0.85\text{ s}$, giữ nguyên $\hat{\mathbf{x}}_k = \mathbf{x}_{takeoff}$ để triệt tiêu hoàn toàn $\Delta Y$. Nếu quá $0.85\text{ s}$, tự động giải phóng khóa để tránh treo vị trí khi Stage 2 dự đoán nhầm.
2. **Kiểm tra giới hạn tốc độ (`accepted_for_heatmap`):** Nếu $\|\mathbf{x}_{raw,k} - \mathbf{x}_{acc}\| > v_{max}\Delta t_{acc} + \delta_{jitter}$ ($v_{max} = 11.0\text{ m/s}$), loại bỏ gai ngoại lai và giữ nguyên $\hat{\mathbf{x}}_{k-1}$.
3. **Làm mượt hàm mũ (EMA):** Với các mẫu mặt đất hợp lệ (và nội suy khi hạ cánh), cập nhật:

$$\hat{\mathbf{x}}_k = \alpha\,\mathbf{x}_{raw,k} + (1 - \alpha)\,\hat{\mathbf{x}}_{k-1}, \qquad \alpha = 0.35$$

---

## 5. Thực Nghiệm & Đánh Giá Kết Quả (10 Phút = 600 Giây)

### 5.1. Dữ liệu huấn luyện, chống rò rỉ dữ liệu & Kết quả huấn luyện `FootJumpNet`
- **Tập Train (4 video độc lập):** `cau_long_5phut-1.mp4` (720p@60fps), `cau_long_5phut.mp4` (720p@25fps), `video1.mp4` (1080p@30fps), `video2.mp4` (1440p@30fps). Từ 4 video này, script `extract_crops.py` tự động dò khung hình sân chuẩn (bỏ qua frame intro đen ở 2 video đầu) và cắt ra 1.000 ảnh crop VĐV nửa sân gần (250 ảnh/video).
- **Gán nhãn 1-Click & Chia tập:** Cả 5 thành viên chia đều mỗi người 200 ảnh, gán nhãn thủ công thu được **965 mẫu sạch** (`890` mẫu `GROUND` và `75` mẫu `JUMP` — chiếm 7.8%), chia phân tầng 80% Train / 20% Val.
- **Kết quả huấn luyện trên Google Colab (T4 GPU, 40 epochs):** Train Loss và Val Loss giảm song song ổn định từ `~1.60` xuống `~0.93` (không quá khớp), sai số định vị chân trên tập Val giảm từ `~20.0 px` xuống `~12.5 px` (trên ảnh crop `128x256`), độ chính xác phân loại nhảy đạt `~92–95%`. Mô hình xuất ra `models/foot_jump_v2.onnx` (`5.92 MB`) chạy suy luận trực tiếp bằng `cv2.dnn` không cần PyTorch.

![Biểu đồ quá trình huấn luyện FootJumpNet trên Google Colab (40 epochs)](outputs/tv4_training_curves.png)

### 5.2. Kết quả thực nghiệm trên Video Test 10 phút độc lập (`video_test_1.mp4`)
- **Video Test độc lập:** `video_test_1.mp4` (`1920x1080 @ 30 FPS`, dài 23.07 phút, **khác hoàn toàn** 4 video tập train). Hệ thống chạy trọn vẹn **10 phút đầu (`18.001` frames)** với trọng số `models/foot_jump_v2.onnx`.
- **Tổng hợp chỉ số thực tế thu được:** `17.448` mẫu phát hiện được VĐV, **`17.221` mẫu hợp lệ** sau bộ lọc ngoại lai, **`966` pha bật nhảy (~5.5%)**, thời gian hoạt động trên góc máy chính **`592.4 giây`** (`09:52 / 10:00`), tổng quãng đường di chuyển đạt **`1.134,88 mét`**.

| Vùng nửa sân gần (10 phút thực tế) | Trước-Trái (Front-L) | Trước-Phải (Front-R) | Giữa-Trái (Mid-L) | Giữa-Phải (Mid-R) | Sau-Trái (Back-L) | Sau-Phải (Back-R) |
|---|---|---|---|---|---|---|
| **Thời gian (giây)** | `35.50` s | `44.53` s | `214.27` s | `219.87` s | `39.70` s | `38.53` s |
| **Tỷ lệ (%)** | `5.99%` | `7.52%` | `36.17%` | **`37.11%`** *(chủ đạo)* | `6.70%` | `6.50%` |

![Heatmap tổng hợp vùng hoạt động 10 phút trên video test độc lập](outputs/heatmap_summary.png)

Kết quả Heatmap thực tế phản ánh chính xác đặc trưng chiến thuật đánh đơn cầu lông: mật độ tập trung cao nhất ở **vùng trung tâm sân (`Mid-L` 36.17% + `Mid-R` 37.11% = 73.28%)** — vị trí trụ phòng thủ/hồi tâm sau mỗi cú đánh — và tỏa đều ra 4 nhánh về 2 góc lưới và 2 góc cuối sân.

### 5.3. Đánh giá định lượng hiệu quả khử lỗi nhảy (`JumpTrajectoryFilter`)

Trên kịch bản kiểm chuẩn có nhãn tọa độ mặt đất thực (`scripts/evaluate.py`, 600 giây / 18.000 frames mô phỏng vật lý tia chiếu thị sai khi bật nhảy $z \in [0.45, 0.72]\text{ m}$), bộ lọc `JumpTrajectoryFilter` cải thiện rõ rệt độ chính xác tọa độ:

| Chỉ số đánh giá (600s / 18.000 frames) | Trước lọc (Raw Homography) | Sau lọc (`JumpTrajectoryFilter`) | Mức cải thiện |
|---|---|---|---|
| **RMSE toàn trận (cm)** | `33.25` cm | `25.35` cm | **Giảm `23.75%`** |
| **RMSE trong pha bật nhảy (cm)** | `86.26` cm | `54.56` cm | **Giảm `36.75%`** |
| **MAE trong pha bật nhảy (cm)** | `66.05` cm | `25.95` cm | **Giảm `60.71%`** |
| **Sai số cực đại trong pha nhảy (cm)** | `637.61` cm | `328.95` cm | **Giảm `48.41%`** |
| **RMSE pha chạy mặt đất (cm)** | `28.54` cm | `23.14` cm | **Giảm `18.91%`** |

![So sánh quỹ đạo trước và sau khi khử sai số thị sai khi nhảy](outputs/tv5_jump_parallax_comparison.png)

---

## 6. Hạn Chế & Hướng Phát Triển

### 6.1. Hạn chế hiện tại
- **Phụ thuộc 1 góc máy cố định:** Hệ thống được thiết kế tối ưu cho góc quay chính diện từ phía sau sân; nếu camera xoay góc rộng hoặc zoom thay đổi tiêu cự liên tục, ma trận Homography cố định sẽ mất độ chính xác.
- **Chưa tái tạo trực tiếp độ cao $z(t)$:** Cơ chế giữ vị trí cất nhảy xử lý tốt các pha nhảy tại chỗ hoặc tiến ít, nhưng với những pha nhảy bay người theo phương ngang quá dài (jump lunge xa > 1m), vị trí thực tế khi trên không chỉ được cập nhật đầy đủ tại thời điểm hạ cánh.
- **Nhạy cảm với che khuất & ánh sáng gắt:** Khi VĐV di chuyển sát lưới bị dải băng trắng của lưới che chân, độ tin cậy định vị bàn chân của Stage 2 có thể giảm nhẹ.

### 6.2. Hướng phát triển tiếp theo
1. Mở rộng `NearCourtPlayerTracker` với gán ID đa đối tượng (Multi-Object Tracking) để hỗ trợ đánh đôi (2 VĐV sân gần) hoặc theo dõi đồng thời cả 2 nửa sân khi có góc máy rộng hơn.
2. Nâng cấp Stage 2 `FootJumpNet` sử dụng chuỗi thời gian ngắn (temporal 3–5 frames) thay vì ảnh đơn lẻ để tăng độ chính xác phân loại nhảy tại các frame chuyển tiếp cất nhảy/hạ cánh.
3. Kết hợp dữ liệu vị trí cầu (shuttlecock tracking) với heatmap VĐV để phân tích phản xạ chiến thuật sau mỗi cú đánh.
