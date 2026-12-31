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
        thrs = self.cfg["thresholds"]
        if "ms_lstm_nores" in model_file:
            self.threshold = float(thrs.get("ms_lstm_nores_prob", 0.9624))
        elif "msrlstm" in model_file:
            self.threshold = float(thrs["msrlstm_prob"])
        else:
            self.threshold = float(thrs["tiny1dcnn_prob"])
        trig = self.cfg["event_trigger"]
        self.svm_trigger_g = float(trig.get("svm_trigger_g", 1.4))
        self.post_wait_samples = int(round(float(trig.get("post_trigger_wait_sec", 0.8)) * self.fs_hz))
        raw_offsets = trig.get("check_offsets_sec", [0.8, 1.2, 1.6, 2.0])
        self.check_offsets_samples = sorted(
            {max(1, int(round(float(sec) * self.fs_hz))) for sec in raw_offsets}
        )
        self.cooldown_sec = float(trig.get("cooldown_sec", 3.0))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(base / model_file), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        self.buf_ch = deque(maxlen=self.win_len)
        self.buf_acc = deque(maxlen=self.win_len)
        self.tilt_trigger_deg = float(trig.get("tilt_trigger_deg", 25.0))
        self.low_angle_prob_min = 0.72
        self.low_angle_deg_min = 20.0
        self.low_angle_peak_g_min = 1.65
        self.tail_gyro_max_dps = 65.0

        self._prev_svm = 1.0
        self._pending_checks: list[int] = []
        self._samples_since_trigger = 0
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
        if not self._pending_checks:
            if svm >= self.svm_trigger_g and (now - self._last_alert_ts) >= self.cooldown_sec:
                offsets = self.check_offsets_samples or [max(1, int(self.post_wait_samples))]
                self._pending_checks = list(offsets)
                self._samples_since_trigger = 0
            return None

        self._samples_since_trigger += 1
        if self._samples_since_trigger < self._pending_checks[0]:
            return None
        self._pending_checks.pop(0)

        arr = np.asarray(self.buf_ch, dtype=np.float32)
        arr_norm = ((arr - self.mean) / self.std)[None, :, :]

        t0 = time.perf_counter()
        logit = float(self.session.run(None, {self.input_name: arr_norm})[0].reshape(-1)[0])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))

        acc_arr = np.asarray(self.buf_acc, dtype=np.float32)
        n_head = max(5, int(0.5 * self.fs_hz))
        n_tail = max(5, int(0.6 * self.fs_hz))
        v1 = acc_arr[:n_head].mean(axis=0)
        v2 = acc_arr[-n_tail:].mean(axis=0)
        cos_v = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
        delta_theta_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_v))))
        peak_svm_g = float(np.max(arr[:, 0]))
        tail_gyro_dps = float(np.mean(arr[-n_tail:, 1]))

        cond_std = (prob >= self.threshold) and (delta_theta_deg >= self.tilt_trigger_deg)
        cond_low = (
            (prob >= max(self.threshold, self.low_angle_prob_min))
            and (delta_theta_deg >= min(self.tilt_trigger_deg, self.low_angle_deg_min))
            and (peak_svm_g >= self.low_angle_peak_g_min)
            and (tail_gyro_dps < self.tail_gyro_max_dps)
        )
        is_fall = cond_std or cond_low

        if is_fall:
            self._pending_checks.clear()
            self._last_alert_ts = now

        return {
            "is_fall": is_fall,
            "prob": prob,
            "threshold": self.threshold,
            "latency_ms": lat_ms,
            "peak_svm_g": peak_svm_g,
            "delta_theta_deg": round(delta_theta_deg, 1),
            "tail_gyro_dps": round(tail_gyro_dps, 1),
        }
