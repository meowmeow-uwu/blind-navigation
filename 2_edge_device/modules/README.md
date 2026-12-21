# 🧩 Edge Device Core Modules Reference

Thư mục `modules/` chứa các thành phần kiến trúc độc lập (micro-modules) phục vụ cho hệ thống điều hướng trên thiết bị biên. Mỗi module tuân thủ nguyên tắc trách nhiệm duy nhất (Single Responsibility Principle) và không phụ thuộc vòng lặp (no circular dependencies).

---

## 📁 Sơ đồ các Sub-Modules

| Thư mục | Trách nhiệm chính | Lớp / File cốt lõi | Đầu vào / Đầu ra chính |
| :--- | :--- | :--- | :--- |
| **[`vision_local/`](./vision_local)** | Nhận diện vật thể cục bộ, camera & khuôn mặt | `YoloOnnxRunner`<br>`YoloNcnnRunner`<br>`ByteTrackerWrapper`<br>`AsyncFaceRecognizer`<br>`FreshestCameraReader` | **In:** BGR Frame ($640 \times 480$)<br>**Out:** Detections / Tracked objects / Face matches |
| **[`tracking/`](./tracking)** | Bám vết đa đối tượng nhẹ chuẩn ECCV 2022 | `byte_tracker.py` (2-Stage IoU) | **In:** Detections high/low conf<br>**Out:** Track IDs ổn định + cờ `announced` chống nói lặp |
| **[`decision/`](./decision)** | Xếp hạng rủi ro va chạm & sinh chỉ dẫn né tránh | `PriorityScorer`<br>`TrackStateManager`<br>`NavigationPolicy` | **In:** Tracked objects<br>**Out:** Thông điệp cảnh báo tiếng Việt ("Né sang phải", "Dừng lại"...) |
| **[`sensors/`](./sensors)** | Driver cảm biến phần cứng (có fallback giả lập) | `mpu6050_driver.py` (I2C 50 Hz)<br>`tof_vl53l1x.py` (ToF)<br>`ultrasonic_hcsr04.py` (30–50 Hz) | **In:** Phần cứng GPIO/I2C hoặc mô phỏng<br>**Out:** Khoảng cách, gia tốc/góc nghiêng |
| **[`safety/`](./safety)** | Phát hiện té ngã & cảnh báo khẩn cấp | `fall_detector.py` (4-Stage FSM) | **In:** Dữ liệu IMU (gia tốc + gyro)<br>**Out:** Trạng thái `NORMAL/FREE_FALL/IMPACT/POST_FALL` |
| **[`audio/`](./audio)** & **[`audio_tts/`](./audio_tts)** | Phát thanh âm thanh độ trễ thấp & đồng bộ dashboard | `AsyncAudioBroker`<br>`AudioManager`<br>`edge_push_client.py`<br>`dashboard_audio_client.py`<br>`vi_labels.py` | **In:** Chuỗi văn bản tiếng Việt / nhãn vật cản<br>**Out:** Âm thanh WAV (`espeak-ng`/TTS), HTTP Stream & push telemetry |
| **[`vision_cloud/`](./vision_cloud)** | Trợ lý mô tả cảnh quan không gian qua mô hình VLM | `vision_cloud_runner.py` | **In:** Frame ảnh tĩnh (384px JPEG)<br>**Out:** Đoạn văn bản 1-2 câu miêu tả môi trường (Qwen-VL / LLaVA / Ollama) |
| **[`utils/`](./utils)** | Bộ công cụ tiện ích phụ trợ đo đạc và trực quan hóa | `PipelineProfiler`<br>`StreamLoader`<br>`Visualizer` | Phân tích latency 5 stage, đồng bộ FPS video và vẽ HUD trực quan |

---

## 🔗 Liên kết mã nguồn
- Xem hướng dẫn chi tiết toàn bộ thiết bị biên tại: [**Module 2 README**](../README.md).
- Điểm khởi chạy chương trình: [**`main.py`**](../main.py) và [**`pipeline_runner.py`**](../pipeline_runner.py).
