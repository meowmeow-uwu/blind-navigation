"""Drop-in Event-Triggered ONNX Fall Verifier cho Raspberry Pi 4 (MPU-6050 @ 50 Hz)."""
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import onnxruntime as ort


class OnnxFallVerifier:
    def __init__(self, deploy_dir: str, model_key: str = "primary_model", num_threads: int = 1):
        base = Path(deploy_dir)
        with open(base / "scaler_params.json", "r", encoding="utf-8") as f:
            self.scaler = json.load(f)
        with open(base / "model_config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.fs_hz = float(self.scaler["fs_hz"])
        self.win_len = int(self.scaler["window_samples"])
        self.mean = np.asarray(self.scaler["channel_mean"], dtype=np.float32)
        self.std = np.asarray(self.scaler["channel_std"], dtype=np.float32)
        self.acc_clip = float(self.scaler.get("accel_clip_g", 8.0))
        self.gyr_clip = float(self.scaler.get("gyro_clip_dps", 500.0))

        model_file = self.cfg[model_key]
        self.threshold = float(
            self.cfg["thresholds"]["msrlstm_prob"]
            if "msrlstm" in model_file
            else self.cfg["thresholds"]["tiny1dcnn_prob"]
        )
        thrs = self.cfg["thresholds"]
        if "ms_lstm_nores" in model_file:
            self.threshold = float(thrs["ms_lstm_nores_prob"])
        elif "msrlstm" in model_file:
            self.threshold = float(thrs["msrlstm_prob"])
        else:
            self.threshold = float(thrs["tiny1dcnn_prob"])
        trig = self.cfg["event_trigger"]
        self.svm_trigger_g = float(trig["svm_trigger_g"])
        self.post_wait_samples = int(round(float(trig["post_trigger_wait_sec"]) * self.fs_hz))
        self.cooldown_sec = float(trig["cooldown_sec"])

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(base / model_file), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        self.buf_ch = deque(maxlen=self.win_len)
        self.buf_acc = deque(maxlen=self.win_len)
        self.tilt_trigger_deg = float(trig.get("tilt_trigger_deg", 35.0))
        thrs = self.cfg["thresholds"]
        if "ms_lstm_nores" in model_file:
            self.threshold = float(thrs["ms_lstm_nores_prob"])
        elif "msrlstm" in model_file:
            self.threshold = float(thrs["msrlstm_prob"])
        else:
            self.threshold = float(thrs["tiny1dcnn_prob"])

        self._prev_svm = 1.0
        self._pending_countdown: Optional[int] = None
        self._last_alert_ts = 0.0

    def push_sample(self, ax: float, ay: float, az: float, gx: float, gy: float, gz: float) -> Optional[Dict[str, Any]]:
        """Gọi ở mỗi mẫu 50 Hz từ MPU6050Driver. Trả về dict khi có sự kiện cần xác nhận."""
        ax = max(-self.acc_clip, min(self.acc_clip, float(ax)))
        ay = max(-self.acc_clip, min(self.acc_clip, float(ay)))
        az = max(-self.acc_clip, min(self.acc_clip, float(az)))
        gx = max(-self.gyr_clip, min(self.gyr_clip, float(gx)))
        gy = max(-self.gyr_clip, min(self.gyr_clip, float(gy)))
        gz = max(-self.gyr_clip, min(self.gyr_clip, float(gz)))

        svm = math.sqrt(ax * ax + ay * ay + az * az)
        gyro_mag = math.sqrt(gx * gx + gy * gy + gz * gz)
        jerk = abs(svm - self._prev_svm) * self.fs_hz
        self._prev_svm = svm

        self.buf_ch.append((svm, gyro_mag, jerk))
        self.buf_acc.append((ax, ay, az))
        if len(self.buf_ch) < self.win_len:
            return None

        now = time.monotonic()
        if self._pending_countdown is None:
            if svm >= self.svm_trigger_g and (now - self._last_alert_ts) >= self.cooldown_sec:
                self._pending_countdown = self.post_wait_samples
            return None

        self._pending_countdown -= 1
        if self._pending_countdown > 0:
            return None

        self._pending_countdown = None
        arr = np.asarray(self.buf_ch, dtype=np.float32)
        arr_norm = ((arr - self.mean) / self.std)[None, :, :]

        t0 = time.perf_counter()
        logit = float(self.session.run(None, {self.input_name: arr_norm})[0].reshape(-1)[0])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))

        acc_arr = np.asarray(self.buf_acc, dtype=np.float32)
        v1 = acc_arr[:max(5, int(0.5 * self.fs_hz))].mean(axis=0)
        v2 = acc_arr[-max(5, int(1.0 * self.fs_hz)):].mean(axis=0)
        cos_v = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
        delta_theta_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_v))))

        is_fall = (prob >= self.threshold) and (delta_theta_deg >= self.tilt_trigger_deg)

        if is_fall:
            self._last_alert_ts = now

        return {
            "is_fall": is_fall,
            "prob": prob,
            "threshold": self.threshold,
            "latency_ms": lat_ms,
            "peak_svm_g": float(np.max(arr[:, 0])),
            "delta_theta_deg": round(delta_theta_deg, 1),
        }
