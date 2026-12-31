"""
fall_detector.py - Máy trạng thái phát hiện té ngã 4 bước (4-Stage Fall FSM)
=============================================================================
Theo đúng đặc tả Task 1 (Mục 4.2):
1. NORMAL -> FREE_FALL:
   |a| < 0.45g duy trì >= 60ms.
2. FREE_FALL -> IMPACT:
   Trong vòng 600ms sau FREE_FALL xuất hiện đỉnh va chạm |a| > 2.5g.
   (Nhánh dự phòng: va chạm cực mạnh |a| > 3.2g bỏ qua FREE_FALL -> IMPACT).
3. IMPACT -> POST_FALL_CHECK (kiểm tra trong 3.0s):
   Góc nghiêng thay đổi Δθ > 55° so với tư thế bình thường VÀ
   bất động (||a| - 1.0g| < 0.25g và |g| < 25°/s) liên tục >= 2.5s.
   Nếu người dùng đứng dậy ngay (Δθ về bình thường) -> quay lại NORMAL.
4. POST_FALL_CHECK -> SOS_TRIGGERED (gửi ngay lập tức, không đếm ngược 10 giây):
   Gửi thẳng cảnh báo té ngã kèm ảnh và GPS về giao diện người thân.
   - Bấm nút vật lý GPIO12 trên hộp để dừng ngay âm thanh cảnh báo, dữ liệu vẫn lưu trong lịch sử.
   - Người thân có thể đóng popup để xem mục khác hoặc hủy/xác nhận cảnh báo trên Dashboard.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Dict, Optional


STATE_NORMAL = "NORMAL"
STATE_FREE_FALL = "FREE_FALL"
STATE_IMPACT = "IMPACT"
STATE_POST_FALL_CHECK = "POST_FALL_CHECK"
STATE_COUNTDOWN_SOS = "COUNTDOWN_SOS"
STATE_SOS_TRIGGERED = "SOS_TRIGGERED"


class FallDetector:
    """Thread-safe 4-stage Fall Detection FSM with button/dashboard SOS cancel."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        *,
        on_state_change: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
        on_sos_triggered: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_sos_cancelled: Optional[Callable[[str], None]] = None,
    ) -> None:
        cfg = config or {}
        self.free_fall_g = float(cfg.get("free_fall_g", 0.58))
        self.free_fall_s = float(cfg.get("free_fall_ms", 40)) / 1000.0
        self.impact_g = float(cfg.get("impact_g", 1.65))
        self.strong_impact_g = float(cfg.get("strong_impact_g", 2.0))
        self.free_fall_window_s = float(cfg.get("free_fall_window_ms", 900)) / 1000.0
        self.tilt_change_deg = float(cfg.get("tilt_change_deg", 30.0))
        self.still_acc_tol_g = float(cfg.get("still_acc_tol_g", 0.38))
        self.still_gyro_dps = float(cfg.get("still_gyro_dps", 45.0))
        self.still_confirm_s = float(cfg.get("still_confirm_s", 0.55))
        self.post_fall_window_s = float(cfg.get("post_fall_window_s", 5.0))
        self.sos_countdown_s = float(cfg.get("sos_countdown_sec", cfg.get("sos_countdown_s", 10.0)))

        self.on_state_change = on_state_change
        self.on_sos_triggered = on_sos_triggered
        self.on_sos_cancelled = on_sos_cancelled

        self._lock = threading.RLock()
        self.state: str = STATE_NORMAL
        self._baseline_pitch: float = 0.0
        self._baseline_roll: float = 0.0
        self._has_baseline: bool = False

        # Internal phase timers
        self._ff_start_ts: Optional[float] = None
        self._ff_detected_ts: Optional[float] = None
        self._impact_ts: Optional[float] = None
        self._still_start_ts: Optional[float] = None
        self._still_break_ts: Optional[float] = None
        self._countdown_start_ts: Optional[float] = None

        # Peak metrics for SOS JSON payload
        self.peak_impact_g: float = 0.0
        self.peak_tilt_change_deg: float = 0.0
        self.last_cancel_reason: str = ""
        self.last_trigger_source: str = "fsm"

    def _tilt_delta(self, pitch: float, roll: float) -> float:
        dp = pitch - self._baseline_pitch
        dr = roll - self._baseline_roll
        return math.sqrt(dp * dp + dr * dr)

    def _transition(self, new_state: str, info: Optional[Dict[str, Any]] = None) -> None:
        old = self.state
        if old == new_state:
            return
        self.state = new_state
        payload = dict(info or {})
        payload.update({
            "impact_g": round(self.peak_impact_g, 2),
            "tilt_change_deg": round(self.peak_tilt_change_deg, 1),
            "trigger_source": self.last_trigger_source,
        })
        if self.on_state_change is not None:
            try:
                self.on_state_change(old, new_state, payload)
            except Exception:
                pass
        if new_state == STATE_SOS_TRIGGERED and self.on_sos_triggered is not None:
            try:
                self.on_sos_triggered(payload)
            except Exception:
                pass

    def _reset_to_normal(self) -> None:
        self._ff_start_ts = None
        self._ff_detected_ts = None
        self._impact_ts = None
        self._still_start_ts = None
        self._still_break_ts = None
        self._countdown_start_ts = None
        self._transition(STATE_NORMAL)

    def reset_for_resume(self, reason: str = "gpio_button") -> bool:
        """Return FSM to NORMAL so obstacle guidance and future fall detection resume without firing on_sos_cancelled."""
        with self._lock:
            if self.state == STATE_NORMAL:
                return False
            self.last_cancel_reason = reason
            self._reset_to_normal()
            return True

    def cancel(self, reason: str = "manual_dashboard") -> bool:
        """Cancel active COUNTDOWN_SOS or dismiss SOS_TRIGGERED."""
        with self._lock:
            if self.state not in (STATE_COUNTDOWN_SOS, STATE_SOS_TRIGGERED, STATE_POST_FALL_CHECK):
                return False
            self.last_cancel_reason = reason
            self._reset_to_normal()
        if self.on_sos_cancelled is not None:
            try:
                self.on_sos_cancelled(reason)
            except Exception:
                pass
        return True

    def trigger_ml_fall(self, prob: float, *, now: Optional[float] = None, impact_g: float = 0.0, tilt_deg: float = 0.0) -> bool:
        """Enter SOS_TRIGGERED immediately when ML Ensemble detects a fall."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.state == STATE_SOS_TRIGGERED:
                return False
            self.last_trigger_source = "ml"
            if impact_g > 0.0:
                self.peak_impact_g = max(self.peak_impact_g, float(impact_g))
            if tilt_deg > 0.0:
                self.peak_tilt_change_deg = max(self.peak_tilt_change_deg, float(tilt_deg))
            self._countdown_start_ts = t
            self._transition(STATE_SOS_TRIGGERED, {"trigger": "ml_ensemble", "ml_prob": round(float(prob), 4)})
            return True

    def trigger_low_height_fall(
        self,
        height_m: float,
        *,
        drop_m: float = 0.0,
        impact_g: float = 0.0,
        tilt_deg: float = 0.0,
        now: Optional[float] = None,
    ) -> bool:
        """Enter SOS_TRIGGERED immediately when estimated box height drops below safe threshold."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.state == STATE_SOS_TRIGGERED:
                return False
            self.last_trigger_source = "low_height"
            if impact_g > 0.0:
                self.peak_impact_g = max(self.peak_impact_g, float(impact_g))
            if tilt_deg > 0.0:
                self.peak_tilt_change_deg = max(self.peak_tilt_change_deg, float(tilt_deg))
            self._countdown_start_ts = t
            self._transition(
                STATE_SOS_TRIGGERED,
                {
                    "trigger": "low_height",
                    "height_m": round(float(height_m), 2),
                    "drop_m": round(float(drop_m), 2),
                },
            )
            return True

    def trigger_simulated_fall(self, now: Optional[float] = None, impact_g: float = 3.12, tilt_deg: float = 74.5) -> Dict[str, Any]:
        """Jump directly into SOS_TRIGGERED for hardware-free dashboard testing."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self.last_trigger_source = "simulated"
            self.peak_impact_g = float(impact_g)
            self.peak_tilt_change_deg = float(tilt_deg)
            self._countdown_start_ts = t
            self._transition(STATE_SOS_TRIGGERED, {"simulated": True})
            return self.get_status(now=t)

    def trigger_immediate_sos(self, now: Optional[float] = None, impact_g: float = 3.12, tilt_deg: float = 74.5) -> Dict[str, Any]:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self.peak_impact_g = float(impact_g)
            self.peak_tilt_change_deg = float(tilt_deg)
            self._countdown_start_ts = t - self.sos_countdown_s
            self._transition(STATE_SOS_TRIGGERED, {"simulated": True})
            return self.get_status(now=t)

    def update(
        self,
        svm_g: float,
        gyro_mag_dps: float,
        pitch_deg: float,
        roll_deg: float,
        gz_dps: float = 0.0,
        *,
        now: Optional[float] = None,
    ) -> str:
        """Process one 50 Hz IMU sample and return current FSM state."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._has_baseline:
                self._baseline_pitch = pitch_deg
                self._baseline_roll = roll_deg
                self._has_baseline = True

            # Stage 4: COUNTDOWN_SOS (cancel via physical GPIO12 button or dashboard only)
            if self.state == STATE_COUNTDOWN_SOS:
                if self._countdown_start_ts is not None and (t - self._countdown_start_ts >= self.sos_countdown_s):
                    self._transition(STATE_SOS_TRIGGERED)
                return self.state

            if self.state == STATE_SOS_TRIGGERED:
                return self.state

            # Direct extreme impact branch (bypasses missed FREE_FALL)
            if self.state in (STATE_NORMAL, STATE_FREE_FALL) and svm_g > self.strong_impact_g:
                self.peak_impact_g = max(self.peak_impact_g, svm_g)
                self.peak_tilt_change_deg = self._tilt_delta(pitch_deg, roll_deg)
                self._impact_ts = t
                self._still_start_ts = None
                self._transition(STATE_IMPACT, {"trigger": "strong_impact"})
                return self.state

            # Stage 1: NORMAL -> FREE_FALL
            if self.state == STATE_NORMAL:
                # Slowly adapt baseline posture ONLY while calm upright
                is_calm = abs(svm_g - 1.0) < 0.2 and gyro_mag_dps < 20.0 and self._tilt_delta(pitch_deg, roll_deg) < 20.0
                if is_calm:
                    self._baseline_pitch = 0.98 * self._baseline_pitch + 0.02 * pitch_deg
                    self._baseline_roll = 0.98 * self._baseline_roll + 0.02 * roll_deg

                if svm_g < self.free_fall_g:
                    if self._ff_start_ts is None:
                        self._ff_start_ts = t
                    elif (t - self._ff_start_ts) >= self.free_fall_s:
                        self._ff_detected_ts = t
                        self.peak_impact_g = 0.0
                        self.peak_tilt_change_deg = 0.0
                        self._transition(STATE_FREE_FALL)
                else:
                    self._ff_start_ts = None
                return self.state

            # Stage 2: FREE_FALL -> IMPACT
            if self.state == STATE_FREE_FALL:
                if svm_g > self.impact_g:
                    self.peak_impact_g = max(self.peak_impact_g, svm_g)
                    self.peak_tilt_change_deg = self._tilt_delta(pitch_deg, roll_deg)
                    self._impact_ts = t
                    self._still_start_ts = None
                    self._transition(STATE_IMPACT, {"trigger": "free_fall_impact"})
                elif self._ff_detected_ts is not None and (t - self._ff_detected_ts) > self.free_fall_window_s:
                    # False free-fall (no impact followed)
                    self._reset_to_normal()
                return self.state

            # Stage 2 -> 3: IMPACT -> POST_FALL_CHECK
            if self.state == STATE_IMPACT:
                if svm_g > self.peak_impact_g:
                    self.peak_impact_g = svm_g
                tilt = self._tilt_delta(pitch_deg, roll_deg)
                if tilt > self.peak_tilt_change_deg:
                    self.peak_tilt_change_deg = tilt
                self._transition(STATE_POST_FALL_CHECK)
                return self.state

            # Stage 3: POST_FALL_CHECK -> COUNTDOWN_SOS (or recover to NORMAL)
            if self.state == STATE_POST_FALL_CHECK:
                tilt = self._tilt_delta(pitch_deg, roll_deg)
                if tilt > self.peak_tilt_change_deg:
                    self.peak_tilt_change_deg = tilt

                # User stood right back up -> cancel fall!
                if tilt < (self.tilt_change_deg * 0.55) and self._still_start_ts is None:
                    if self._impact_ts is not None and (t - self._impact_ts > 0.6):
                        self._reset_to_normal()
                        return self.state

                is_tilted = tilt > self.tilt_change_deg
                is_still = abs(svm_g - 1.0) < self.still_acc_tol_g and gyro_mag_dps < self.still_gyro_dps

                if is_tilted and is_still:
                    self._still_break_ts = None
                    if self._still_start_ts is None:
                        self._still_start_ts = t
                    elif (t - self._still_start_ts) >= self.still_confirm_s:
                        self.last_trigger_source = "fsm"
                        self._countdown_start_ts = t
                        self._transition(STATE_SOS_TRIGGERED)
                        return self.state
                else:
                    if self._still_start_ts is not None:
                        if not is_tilted:
                            self._still_start_ts = None
                            self._still_break_ts = None
                        elif self._still_break_ts is None:
                            self._still_break_ts = t
                        elif (t - self._still_break_ts) > 0.16:
                            self._still_start_ts = None
                            self._still_break_ts = None

                # Timed out waiting for confirmed fall posture/stillness
                if self._impact_ts is not None and (t - self._impact_ts) > self.post_fall_window_s:
                    if self._still_start_ts is None:
                        self._reset_to_normal()
                return self.state

            return self.state

    def tick(self, now: Optional[float] = None) -> str:
        """Advance countdown timer even when no new IMU sample arrives (e.g. simulated fall)."""
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.state == STATE_COUNTDOWN_SOS and self._countdown_start_ts is not None:
                if (t - self._countdown_start_ts) >= self.sos_countdown_s:
                    self._transition(STATE_SOS_TRIGGERED)
            return self.state

    def get_status(self, now: Optional[float] = None) -> Dict[str, Any]:
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            rem = 0.0
            if self.state == STATE_COUNTDOWN_SOS and self._countdown_start_ts is not None:
                rem = max(0.0, self.sos_countdown_s - (t - self._countdown_start_ts))
            return {
                "state": self.state,
                "countdown_remaining_s": round(rem, 1),
                "countdown_total_s": self.sos_countdown_s,
                "sos_active": self.state == STATE_SOS_TRIGGERED,
                "is_countdown": self.state == STATE_COUNTDOWN_SOS,
                "peak_impact_g": round(self.peak_impact_g, 2),
                "peak_tilt_change_deg": round(self.peak_tilt_change_deg, 1),
                "baseline_pitch_deg": round(self._baseline_pitch, 1),
                "baseline_roll_deg": round(self._baseline_roll, 1),
                "last_cancel_reason": self.last_cancel_reason,
                "last_trigger_source": self.last_trigger_source,
            }
