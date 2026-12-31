# BlindNav Edge Web Dashboard (Raspberry Pi 4)

Backend FastAPI + Frontend Dashboard phục vụ trực tiếp trên thiết bị biên Raspberry Pi 4 (hoặc máy PC để test/demo).

## Tính năng chính
- **Tự động phát hiện toàn bộ model có sẵn** trong `1_model_development/weights/` và `2_edge_device/modules/vision_local/models/`:
  - NCNN FP32 (`in0/out0` ROD-25 và `images/output` COCO-80 DFL)
  - ONNX FP32 & INT8 (`[1,29,N]` ROD-25, `[1,84,N]` COCO-80, `[1,300,6]` YOLO26n end-to-end)
- **Đổi nóng (Hot-swap) Model & Thuật toán Tracking ngay trên giao diện**:
  - `edge_bytetrack` (ByteTrack 2-Stage — khuyên dùng trên Pi 4)
  - `sort` (Kalman 2D + IoU 1 tầng)
  - `deepsort` (Kalman + Re-ID 128-D)
  - `raw_yolo` (Baseline không tracking)
- **Chịu lỗi phần cứng (Graceful Degradation, không crash)**:
  - Thiếu **Camera** → phát `WARNING`, tự chuyển sang video mẫu (`walking_scene.mp4` / `example.mp4`) hoặc ảnh Standby.
  - Thiếu **Cảm biến siêu âm HC-SR04** (`RPi.GPIO` / echo timeout) → phát `WARNING`, vẫn chạy với chế độ mô phỏng/offline.
  - Thiếu **Module GPS** (`pyserial` / serial port / chưa fix vệ tinh) → phát `WARNING`, giữ tọa độ mặc định/gần nhất.
  - Lỗi nạp model mới → **giữ nguyên model cũ đang chạy** và trả thông báo lỗi rõ ràng qua API.
- **Global Exception Handlers**: mọi lỗi REST API trả JSON có cấu trúc `{ok: false, code, severity, error, detail}`.
- **Realtime**: MJPEG stream (`/api/video_feed`) kèm bounding box + track ID + khoảng cách, và WebSocket telemetry (`/ws/telemetry`).
- **SOS & An toàn**: quản lý trạng thái cảnh báo té ngã / khẩn cấp, hủy báo động, giả lập SOS và ảnh chụp sự kiện gần nhất.
- **VLM mô tả cảnh (On-demand)**: tích hợp nút bấm vật lý GPIO (`hardware/vlm_button.py`) và endpoint gọi mô hình VLM (Ollama GPU / API).
- **TTS tiếng Việt & Lazy Cache**: cache file WAV cục bộ (`tts_cache.py`) để giảm độ trễ phát âm thanh cảnh báo.
- **Fine-tuning trên Dashboard**: upload dataset YOLO ZIP, nhập tên class, chọn checkpoint PyTorch, theo dõi epoch và tự đăng ký/nạp model mới sau khi train thành công.

## Cài đặt & Chạy

```bash
cd blind-navigation/3_web_dashboard
# Cài dependencies (trong venv hoặc trực tiếp trên Raspberry Pi 4):
pip install -r backend/requirements.txt

# Khởi chạy:
./run.sh
# Hoặc:
python3 -m uvicorn backend.app:app --host 0.0.0.0 --port 8080
```

Sau đó mở trình duyệt: `http://<ip-cua-pi>:8080` (hoặc `http://127.0.0.1:8080`).

### Fine-tuning model từ web

Fine-tuning cần PyTorch/Ultralytics và nên chạy trên PC/GPU có đủ bộ nhớ; dashboard vẫn chạy bình thường nếu máy chưa cài runtime này. Cài thêm dependencies trên backend:

```bash
pip install -r backend/requirements-training.txt
```

Nếu chỉ chạy Dashboard trên Raspberry Pi, cài `backend/requirements.txt`. Fine-tuning và YOLO-World nên chạy trên PC có đủ RAM/GPU. Khi tải PyTorch bị `ConnectionResetError`, có thể thử lại bằng `python3 -m pip install --retries 10 --timeout 120 -r backend/requirements-training.txt` trong môi trường Python dùng để chạy Dashboard.

Dashboard mặc định dùng giao diện sáng. Thanh **Âm lượng loa** ở phần phát giọng nói lưu mức âm lượng cho lần phát tiếp theo. Âm lượng đầu ra còn phụ thuộc mixer và loa của hệ điều hành.

Trong tab **Fine-tuning Model**, chọn tối đa 200 ảnh JPG/PNG/BMP/WebP (tổng dung lượng tối đa 2 GiB) và checkpoint PyTorch. Nhập mỗi class mới trên một dòng. Có thể nhập thêm mô tả tiếng Anh theo cùng thứ tự, ví dụ `stair step`. YOLO-World tự tạo bounding box cho class mới và checkpoint tự gán nhãn class cũ. Kiểm tra ảnh xem trước rồi xác nhận huấn luyện hoặc hủy. Nếu YOLO-World không tìm thấy một class, hãy thử ảnh rõ hơn hoặc đổi mô tả. Nhãn tự động có thể sai hoặc bỏ sót.

Lần đầu dùng class mới cần Internet để tải trọng số YOLO-World và các phụ thuộc liên quan. Có thể đặt biến môi trường `BLINDNAV_YOLO_WORLD_WEIGHTS` trỏ tới file `yolov8s-worldv2.pt` có sẵn. Nên dùng PC có GPU. Hỗ trợ `imgsz` 320 hoặc 640, tối đa 300 epoch.

Checkpoint `best.pt` và metadata được lưu tại `1_model_development/runs/dashboard_finetuning/`. Model mới sẽ xuất hiện trong registry và dashboard tự thử hot-swap sang model đó; nếu nạp model thất bại, checkpoint vẫn được giữ nguyên và trạng thái lỗi hiển thị trên trang tiến trình. Ảnh tải lên và dataset tạm có nhãn tự động sẽ được xóa sau khi tác vụ kết thúc.

## Các API chính
- `GET /api/health` — Kiểm tra tình trạng (`healthy` / `degraded`)
- `GET /api/status` — Toàn bộ telemetry (model, tracker, camera, ultrasonic, GPS, warnings, CPU/RAM/Temp)
- `GET /api/models` · `POST /api/models/select` — Danh sách & đổi nóng model YOLO
- `GET /api/training/models` · `POST /api/training/jobs` · `GET /api/training/jobs` · `GET /api/training/jobs/{job_id}` — Chọn checkpoint, fine-tuning nền và xem danh sách/tiến trình job
- `GET /api/trackers` · `POST /api/trackers/select` — Danh sách & đổi nóng thuật toán tracking
- `GET /api/hardware` · `POST /api/hardware/reconnect` — Trạng thái & kết nối lại phần cứng
- `POST /api/hardware/camera/source` — Đổi nguồn (`auto` / `camera` / `video` / `standby`)
- `POST /api/hardware/simulate` — Giả lập kịch bản (`normal`, `emergency`, `invisible`, `geofence`)
- `POST /api/distance/mode` · `POST /api/gps/set_home` — Đổi chế độ ước lượng khoảng cách & đặt tọa độ nhà (Geofence)
- `GET /api/sos/status` · `POST /api/sos/cancel` · `POST /api/sos/simulate` · `GET /api/sos/latest_image` — Trạng thái, hủy, giả lập SOS & ảnh chụp mới nhất
- `GET /api/vlm/status` · `POST /api/vlm/describe` — Trạng thái & kích hoạt mô tả cảnh VLM
- `POST /api/tts` — Phát/kiểm tra TTS tiếng Việt (kèm Lazy Cache)
- `GET /api/warnings` · `GET /api/logs` · `DELETE /api/logs` · `GET /api/alerts` · `POST /api/alerts/ack`
- `GET/PUT /api/settings` · `POST /api/settings/reset`
- `GET /api/video_feed` · `GET /api/snapshot` · `WS /ws/telemetry`
