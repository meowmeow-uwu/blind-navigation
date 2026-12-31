from __future__ import annotations

import importlib.util
import json
import math
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np


class OnnxFallAdapter:
    def __init__(
        self,
        onnx_dir: str | Path,
        *,
        model_key: str = "primary_model",
        thr: Optional[float] = None,
        tilt_trigger_deg: Optional[float] = None,
        cooldown_s: float = 10.0,
        num_threads: int = 1,
        on_fl: Optional[Callable[[float, Dict[str, Any]], None]] = None,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        self.model_key = model_key
        self.cld_s = float(cooldown_s)
        self.hit_n = 1      # giữ tương thích với engine.py
        self.str_s = 0.50   # giữ tương thích với engine.py
        self._on_fl = on_fl

        self.ok = False
        self.msg = ""
        self._thr = 0.50
        self.tilt_trigger_deg = 25.0
        self._model_file = ""
        self._verifier = None
        self._fs_hz = 50.0
        self._acc_buf: deque[tuple[float, float, float]] = deque(maxlen=150)
        self._gyro_buf: deque[float] = deque(maxlen=150)

        self._q: queue.Queue[tuple[float, float, float, float, float, float]] = queue.Queue(maxsize=256)
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_prob = 0.0
        self._last_delta_theta = 0.0
        self._last_impact_g = 0.0
        self._last_infer_ts = 0.0
        self._last_trigger_ts = 0.0

        self._load(num_threads=num_threads, thr_override=thr, tilt_override=tilt_trigger_deg)

    @property
    def thr(self) -> float:
        return self._thr

    @thr.setter
    def thr(self, value: float) -> None:
        self._thr = float(value)
        if self._verifier is not None:
            self._verifier.threshold = self._thr

    def _load(self, *, num_threads: int, thr_override: Optional[float], tilt_override: Optional[float]) -> None:
        cfg_path = self.onnx_dir / "model_config.json"
        infer_path = self.onnx_dir / "pi4_fall_onnx_infer.py"
        if not cfg_path.exists() or not infer_path.exists():
            self.msg = f"Thiếu model_config.json hoặc pi4_fall_onnx_infer.py trong {self.onnx_dir}"
            return
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self._model_file = str(cfg.get(self.model_key, "ms_lstm_nores_50hz.onnx"))
            if not (self.onnx_dir / self._model_file).exists():
                self.msg = f"Thiếu file model {self._model_file} trong {self.onnx_dir}"
                return

            thrs = cfg.get("thresholds", {})
            if thr_override is not None:
                self._thr = float(thr_override)
            elif "ms_lstm_nores" in self._model_file:
                self._thr = float(thrs.get("ms_lstm_nores_prob", 0.9624))
            elif "msrlstm" in self._model_file:
                self._thr = float(thrs.get("msrlstm_prob", 0.8331))
            else:
                self._thr = float(thrs.get("tiny1dcnn_prob", 0.7859))

            trig = cfg.get("event_trigger", {})
            self.tilt_trigger_deg = float(
                tilt_override if tilt_override is not None else min(float(trig.get("tilt_trigger_deg", 25.0)), 25.0)
            )

            spec = importlib.util.spec_from_file_location("blindnav_pi4_fall_infer", str(infer_path))
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)

            self._verifier = mod.OnnxFallVerifier(
                str(self.onnx_dir),
                model_key=self.model_key,
                num_threads=num_threads,
            )
            self._verifier.threshold = self._thr
            self._verifier.svm_trigger_g = min(float(getattr(self._verifier, "svm_trigger_g", 1.55)), 1.40)
            self._verifier.tilt_trigger_deg = self.tilt_trigger_deg
            self._verifier.cooldown_sec = min(float(getattr(self._verifier, "cooldown_sec", 3.0)), 3.0)
            self._fs_hz = float(getattr(self._verifier, "fs_hz", 50.0))
            if hasattr(self._verifier, "post_wait_samples"):
                self._verifier.post_wait_samples = min(
                    int(self._verifier.post_wait_samples),
                    int(round(0.8 * self._fs_hz)),
                )
            if hasattr(self._verifier, "check_offsets_samples"):
                raw_offsets = trig.get("check_offsets_sec", [0.8, 1.2, 1.6, 2.0])
                self._verifier.check_offsets_samples = sorted(
                    {max(1, int(round(float(sec) * self._fs_hz))) for sec in raw_offsets}
                )
            win_len = int(getattr(self._verifier, "win_len", 150))
            self._acc_buf = deque(maxlen=win_len)
            self._gyro_buf = deque(maxlen=win_len)
            self.ok = True
            self.msg = f"ONNX sẵn sàng: {self._model_file} (thr={self._thr:.4f}, Δθ>={self.tilt_trigger_deg:.0f}°)"
        except Exception as exc:
            self.ok = False
            self.msg = f"Không nạp được Fall ONNX: {exc}"

    def start(self) -> None:
        if not self.ok or (self._thread is not None and self._thread.is_alive()):
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._worker, name="OnnxFallWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def set_rot(self, _rot: Any) -> None:
        # MS-LSTM (No-Res) dùng đặc trưng bất biến hướng nên không cần ma trận xoay
        return None

    def push(self, ax: float, ay: float, az: float, gx: float, gy: float, gz: float) -> None:
        if not self.ok:
            return
        try:
            self._q.put_nowait((float(ax), float(ay), float(az), float(gx), float(gy), float(gz)))
        except queue.Full:
            pass

    def _compute_delta_theta_and_peak(self) -> tuple[float, float, float]:
        arr = np.asarray(self._acc_buf, dtype=np.float32)
        if len(arr) < max(10, int(1.5 * self._fs_hz)):
            return 0.0, 0.0, 0.0
        n_head = max(5, int(0.5 * self._fs_hz))
        n_tail = max(5, int(0.6 * self._fs_hz))
        v1 = arr[:n_head].mean(axis=0)
        v2 = arr[-n_tail:].mean(axis=0)
        cos_v = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))
        delta_theta = math.degrees(math.acos(max(-1.0, min(1.0, cos_v))))
        peak_svm = float(np.max(np.linalg.norm(arr, axis=1)))
        tail_gyro = float(np.mean(list(self._gyro_buf)[-n_tail:])) if self._gyro_buf else 0.0
        return delta_theta, peak_svm, tail_gyro

    def _worker(self) -> None:
        while not self._stop_ev.is_set():
            try:
                ax, ay, az, gx, gy, gz = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._acc_buf.append((ax, ay, az))
            self._gyro_buf.append(math.sqrt(gx * gx + gy * gy + gz * gz))
            try:
                res = self._verifier.push_sample(ax, ay, az, gx, gy, gz)
            except Exception:
                continue
            if not res:
                continue

            prob = float(res.get("prob", 0.0))
            delta_theta, peak_svm, tail_gyro = self._compute_delta_theta_and_peak()
            now = time.monotonic()
            self._last_prob = prob
            self._last_delta_theta = delta_theta
            self._last_impact_g = peak_svm
            self._last_infer_ts = time.time()

            cond_std = prob >= self._thr and delta_theta >= self.tilt_trigger_deg
            cond_low = (
                prob >= max(self._thr, 0.72)
                and delta_theta >= min(self.tilt_trigger_deg, 20.0)
                and peak_svm >= 1.65
                and tail_gyro < 65.0
            )
            if (
                (cond_std or cond_low)
                and (now - self._last_trigger_ts) >= self.cld_s
                and self._on_fl is not None
            ):
                self._last_trigger_ts = now
                self._on_fl(
                    prob,
                    {
                        "impact_g": round(peak_svm, 2),
                        "delta_theta_deg": round(delta_theta, 1),
                        "tail_gyro_dps": round(tail_gyro, 1),
                        "model": self._model_file,
                    },
                )

    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.ok,
            "running": bool(self._thread is not None and self._thread.is_alive()),
            "model": self._model_file,
            "threshold": round(self._thr, 4),
            "tilt_trigger_deg": self.tilt_trigger_deg,
            "last_prob": round(self._last_prob, 4),
            "last_delta_theta_deg": round(self._last_delta_theta, 1),
            "last_impact_g": round(self._last_impact_g, 2),
            "last_infer_ts": self._last_infer_ts,
            "message": self.msg,
        }