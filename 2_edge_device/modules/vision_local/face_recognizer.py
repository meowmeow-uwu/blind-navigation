import os
import time
import queue
import threading
import numpy as np
import cv2


class AsyncFaceRecognizer:
    def __init__(
        self,
        yunet_path: str,
        sface_path: str,
        gallery_dir: str,
        cosine_threshold: float = 0.45,
        cooldown_sec: float = 20.0,
        max_attempts_per_track: int = 5,
    ):
        self.cosine_threshold = cosine_threshold
        self.cooldown_sec = cooldown_sec
        self.max_attempts = max_attempts_per_track

        # Khởi tạo YuNet & SFace chạy CPU trên Raspberry Pi
        self.detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (160, 160), score_threshold=0.7, nms_threshold=0.3
        )
        self.recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

        # Tải vector đặc trưng người thân từ thư mục gallery_dir/<Ten_Nguoi>/*.jpg
        self.gallery = self._load_gallery(gallery_dir)

        # Bộ nhớ đệm theo track_id của ByteTrack
        self.track_identity = {}       # {track_id: "Mẹ"}
        self.track_attempts = {}       # {track_id: số lần đã thử nhận diện}
        self.last_announced = {}       # {"Mẹ": timestamp}

        # Hàng đợi bất đồng bộ (chỉ giữ 1 tác vụ mới nhất để không trễ FPS)
        self._task_queue = queue.Queue(maxsize=1)
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _load_gallery(self, gallery_dir: str) -> dict:
        """Trích xuất embedding trung bình cho từng người thân."""
        gallery = {}
        if not os.path.exists(gallery_dir):
            return gallery

        for person_name in os.listdir(gallery_dir):
            person_path = os.path.join(gallery_dir, person_name)
            if not os.path.isdir(person_path):
                continue

            embeddings = []
            for img_name in os.listdir(person_path):
                img = cv2.imread(os.path.join(person_path, img_name))
                if img is None:
                    continue
                h, w = img.shape[:2]
                self.detector.setInputSize((w, h))
                _, faces = self.detector.detect(img)
                if faces is not None and len(faces) > 0:
                    aligned = self.recognizer.alignCrop(img, faces[0])
                    feat = self.recognizer.feature(aligned)
                    embeddings.append(feat)

            if embeddings:
                mean_feat = np.mean(embeddings, axis=0)
                mean_feat /= np.linalg.norm(mean_feat)
                gallery[person_name] = mean_feat
        return gallery

    def submit_person_track(self, frame: np.ndarray, track_id: int, bbox: tuple, distance_m: float):
        """Gọi hàm này từ vòng lặp chính khi YOLO + ByteTrack phát hiện 'person'."""
        if not self.gallery:
            return

        # 1. Chỉ quét trong vùng khoảng cách tối ưu (1.0m - 3.5m)
        if not (1.0 <= distance_m <= 3.5):
            return

        # 2. Nếu track_id này đã nhận diện xong hoặc đã thử quá số lần cho phép -> bỏ qua
        if track_id in self.track_identity:
            return
        if self.track_attempts.get(track_id, 0) >= self.max_attempts:
            return

        # 3. Cắt 40% phần trên của bounding box 'person' (vùng đầu/mặt)
        x1, y1, x2, y2 = map(int, bbox)
        h_frame, w_frame = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_frame, x2), min(h_frame, y2)
        head_y2 = y1 + int((y2 - y1) * 0.45)

        if (x2 - x1) < 40 or (head_y2 - y1) < 40:
            return

        head_crop = frame[y1:head_y2, x1:x2].copy()

        # Đẩy vào queue không chờ (non-blocking)
        if not self._task_queue.full():
            self._task_queue.put_nowait((track_id, head_crop))

    def _worker_loop(self):
        while self._running:
            try:
                track_id, crop = self._task_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            self.track_attempts[track_id] = self.track_attempts.get(track_id, 0) + 1
            h, w = crop.shape[:2]
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(crop)

            if faces is not None and len(faces) > 0:
                aligned = self.recognizer.alignCrop(crop, faces[0])
                feat = self.recognizer.feature(aligned)

                best_name = None
                best_score = -1.0
                for name, ref_feat in self.gallery.items():
                    score = self.recognizer.match(
                        feat, ref_feat, cv2.FaceRecognizerSF_FR_COSINE
                    )
                    if score > best_score:
                        best_score = score
                        best_name = name

                if best_score >= self.cosine_threshold and best_name:
                    self.track_identity[track_id] = best_name

    def get_announcement(self, track_id: int, direction: str, distance_m: float) -> str | None:
        """Trả về câu thông báo nếu nhận diện được người thân và hết thời gian cooldown."""
        name = self.track_identity.get(track_id)
        if not name:
            return None

        now = time.time()
        if now - self.last_announced.get(name, 0.0) < self.cooldown_sec:
            return None

        self.last_announced[name] = now
        return f"{name} đang ở {direction}, cách {distance_m:.1f} mét"

    def stop(self):
        self._running = False
