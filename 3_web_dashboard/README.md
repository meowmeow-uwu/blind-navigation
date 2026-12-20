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

## Các API chính
- `GET /api/health` — Kiểm tra tình trạng (`healthy` / `degraded`)
- `GET /api/status` — Toàn bộ telemetry (model, tracker, camera, ultrasonic, GPS, warnings, CPU/RAM/Temp)
- `GET /api/models` · `POST /api/models/select` — Danh sách & đổi nóng model YOLO
- `GET /api/trackers` · `POST /api/trackers/select` — Danh sách & đổi nóng thuật toán tracking
- `GET /api/hardware` · `POST /api/hardware/reconnect` — Trạng thái & kết nối lại phần cứng
- `POST /api/hardware/camera/source` — Đổi nguồn (`auto` / `camera` / `video` / `standby`)
- `POST /api/hardware/simulate` — Giả lập kịch bản (`normal`, `emergency`, `invisible`, `geofence`)
- `GET /api/warnings` · `GET /api/logs` · `GET /api/alerts` · `GET/PUT /api/settings`
- `GET /api/video_feed` · `GET /api/snapshot` · `WS /ws/telemetry`
