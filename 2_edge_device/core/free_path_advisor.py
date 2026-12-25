"""
free_path_advisor.py - Chỉ lối đi trống 3 vùng (LEFT/CENTER/RIGHT) & Ưu tiên TTC
================================================================================
Thực hiện đầy đủ đặc tả Task 1 (Mục 3):
- Chia khung hình W thành 3 hành lang:
    LEFT   : xc < 0.35 * W
    CENTER : 0.35 * W <= xc <= 0.65 * W
    RIGHT  : xc > 0.65 * W
- Tính Time-to-Collision (TTC = d / v_close) khi v_close > 0.25 m/s.
- Phân tầng ưu tiên P0 / P1 / P2:
    P0 (Khẩn cấp)    : d_us < 0.8m HOẶC (TTC < 1.8s và d < 3.0m) -> ngắt TTS + bíp nhanh
    P1 (Cảnh báo cao): vật cản CENTER 0.8m..2.5m HOẶC TTC < 3.5s -> gợi ý lối trống
    P2 (Thông tin)   : vật cản LEFT/RIGHT <= 2.0m (cooldown dài 4-6s)
- FreePathAdvisor:
    Dz = min(d_i in zone) (mặc định 5.0m); CENTER = min(D_CENTER_cam, d_us).
    Zone trống nếu Dz >= 2.0m.
- Chống spam loa theo Track ID: cooldown 4.0s, báo lại khi giảm >= 0.5m hoặc nhảy lên P0.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Short Vietnamese names covering ROD-25 & COCO-80
VI_OBJECT_NAMES: Dict[str, str] = {
    "person": "người",
    "bike": "xe đạp",
    "bicycle": "xe đạp",
    "car": "ô tô",
    "motorcycle": "xe máy",
    "bus": "xe buýt",
    "truck": "xe tải",
    "train": "tàu",
    "stairs": "cầu thang",
    "manhole": "hố ga",
    "electrical pole": "cột điện",
    "pole": "cột",
    "electrical box": "tủ điện",
    "guard rail": "lan can",
    "traffic cone": "cọc chắn",
    "traffic sign": "biển báo",
    "teraffic barrel": "thùng chắn",
    "fire hydrant": "trụ nước",
    "dustbin": "thùng rác",
    "bench": "ghế dài",
    "chair": "ghế",
    "couch": "ghế sofa",
    "dining table": "bàn",
    "table": "bàn",
    "door": "cửa",
    "bed": "giường",
    "plant pot": "chậu cây",
    "potted plant": "chậu cây",
    "bicycle rack": "giá xe",
    "dog": "chó",
    "cat": "mèo",
    "backpack": "ba lô",
    "suitcase": "vali",
    "vật cản": "vật cản",
    "vật cản (siêu âm)": "vật cản",
}

IGNORED_CLASSES = {"road", "building", "pedestrian crosswalk", "tree", "traffic light"}

ZONE_VI = {"LEFT": "bên trái", "CENTER": "trước mặt", "RIGHT": "bên phải"}


try:
    from modules.audio.vi_labels import normalize_label_vi as _shared_normalize_label_vi
except Exception:
    _shared_normalize_label_vi = None


def vi_name(class_name: str) -> str:
    if _shared_normalize_label_vi is not None:
        res = _shared_normalize_label_vi(class_name)
        return res.lower() if res is not None else "vật cản"
    return VI_OBJECT_NAMES.get((class_name or "").strip().lower(), "vật cản")


def format_approach_phrase(
    class_name: str,
    zone: str,
    distance_m: Optional[float],
    *,
    ultrasonic_measured: bool = False,
) -> str:
    """Say what obstacle is where; include distance only for a sonar measurement."""
    direction = {"LEFT": "bên trái", "CENTER": "phía trước", "RIGHT": "bên phải"}.get(
        (zone or "").upper(), "phía trước"
    )
    phrase = f"Có {vi_name(class_name)} {direction}"
    if ultrasonic_measured and distance_m is not None and math.isfinite(float(distance_m)) and float(distance_m) > 0:
        distance = f"cách {float(distance_m):.1f}".replace(".", ",") + " mét"
        phrase += f", {distance}"
    return phrase + "."


def is_whitelisted_obstacle(class_name: str) -> bool:
    if _shared_normalize_label_vi is not None:
        return _shared_normalize_label_vi(class_name) is not None
    return (class_name or "").strip().lower() not in IGNORED_CLASSES


def map_corridor_zone(
    bbox: Tuple[int, int, int, int] | List[int],
    frame_width: int,
    left_ratio: float = 0.35,
    right_ratio: float = 0.65,
) -> str:
    """Map bounding box horizontal center to LEFT / CENTER / RIGHT corridor."""
    if frame_width <= 0:
        return "CENTER"
    xc = (float(bbox[0]) + float(bbox[2])) / 2.0
    if xc < left_ratio * frame_width:
        return "LEFT"
    if xc > right_ratio * frame_width:
        return "RIGHT"
    return "CENTER"


def compute_ttc(distance_m: Optional[float], closing_speed_mps: Optional[float], min_closing_mps: float = 0.25) -> float:
    """Compute TTC (seconds). Returns math.inf if stationary or moving away."""
    if distance_m is None or closing_speed_mps is None:
        return math.inf
    d = float(distance_m)
    v = float(closing_speed_mps)
    if d <= 0.0:
        return 0.0
    if v > min_closing_mps:
        return round(d / v, 2)
    return math.inf


@dataclass
class NavigationCue:
    """Structured guidance output from FreePathAdvisor."""

    priority: str                      # "P0" | "P1" | "P2" | "NONE"
    text: str                          # Short Vietnamese TTS phrase (<2s)
    beep_pattern: str                  # "rapid" | "warn" | "none"
    free_direction: str                # "LEFT" | "RIGHT" | "CENTER" | "STOP_OR_SLOW"
    should_speak: bool                 # True if passed per-track cooldown / preemption
    zone_distances: Dict[str, float] = field(default_factory=dict)
    zone_clear: Dict[str, bool] = field(default_factory=dict)
    top_ttc_sec: Optional[float] = None
    top_track_id: Optional[int] = None
    top_class: str = ""
    top_zone: str = ""
    top_distance_m: Optional[float] = None
    beep_interval_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class FreePathAdvisor:
    """Evaluates 3 spatial corridors, TTC priority tiers, and anti-spam track cooldowns."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        self.left_ratio = float(cfg.get("left_ratio", 0.35))
        self.right_ratio = float(cfg.get("right_ratio", 0.65))
        self.clear_dist_m = float(cfg.get("clear_dist_m", 2.0))
        self.default_clear_m = float(cfg.get("default_clear_m", 5.0))
        self.closing_speed_min_mps = float(cfg.get("closing_speed_min_mps", 0.25))
        self.p0_us_dist_m = float(cfg.get("p0_us_dist_m", 1.0))
        self.ttc_urgent_sec = float(cfg.get("ttc_urgent_sec", 1.8))
        self.ttc_urgent_max_dist_m = float(cfg.get("ttc_urgent_max_dist_m", 3.0))
        self.p1_center_max_m = float(cfg.get("p1_center_max_m", 3.0))
        self.ttc_warn_sec = float(cfg.get("ttc_warn_sec", 3.5))
        self.p2_side_max_m = float(cfg.get("p2_side_max_m", 3.0))
        self.track_cooldown_s = float(cfg.get("track_cooldown_s", 8.0))
        self.p2_cooldown_s = float(cfg.get("p2_cooldown_s", 10.0))
        self.semantic_cooldown_s = float(cfg.get("semantic_cooldown_s", 10.0))
        self.phrase_cooldown_s = float(cfg.get("phrase_cooldown_s", 8.0))
        self.redistance_delta_m = float(cfg.get("redistance_delta_m", 0.5))

        # Track ID -> (last_time_monotonic, last_distance_m, last_priority)
        self._history: Dict[int, Tuple[float, float, str]] = {}
        # Global Track-ID-independent semantic cooldown: (label_vi, zone) -> (last_ts, last_dist)
        self._semantic_history: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self._phrase_history: Dict[str, float] = {}
        self._last_p0_time: float = -100.0
        self._last_untracked_time: float = -100.0

    def reset(self) -> None:
        self._history.clear()
        self._semantic_history.clear()
        self._phrase_history.clear()
        self._last_p0_time = -100.0
        self._last_untracked_time = -100.0

    def _prune(self, now: float) -> None:
        if len(self._history) > 120:
            self._history = {k: v for k, v in self._history.items() if now - v[0] < 30.0}

    def _can_announce(self, tid: int, dist_m: float, priority: str, now: float) -> bool:
        if priority == "P0":
            # Immediate alert for P0 with brief anti-stutter guard (0.9s)
            if tid >= 0:
                prev = self._history.get(tid)
                if prev is not None and prev[2] == "P0" and (now - prev[0] < 1.2):
                    return False
                self._history[tid] = (now, dist_m, priority)
            else:
                if now - self._last_p0_time < 1.2:
                    return False
            self._last_p0_time = now
            return True

        cooldown = self.p2_cooldown_s if priority == "P2" else self.track_cooldown_s
        if tid < 0:
            if now - self._last_untracked_time < cooldown:
                return False
            self._last_untracked_time = now
            return True

        prev = self._history.get(tid)
        if prev is None:
            self._history[tid] = (now, dist_m, priority)
            return True

        last_ts, last_dist, _last_prio = prev
        # Re-announce if distance dropped >= 0.5m OR cooldown expired
        if (last_dist - dist_m >= self.redistance_delta_m) or (now - last_ts >= cooldown):
            self._history[tid] = (now, dist_m, priority)
            return True
        return False

    def advise(
        self,
        obstacles: List[Any],
        frame_width: int = 640,
        us_distance_m: Optional[float] = None,
        *,
        now: Optional[float] = None,
    ) -> NavigationCue:
        """Analyze obstacles + ultrasonic reading and return NavigationCue."""
        ts = time.monotonic() if now is None else float(now)
        self._prune(ts)

        zone_min: Dict[str, float] = {
            "LEFT": self.default_clear_m,
            "CENTER": self.default_clear_m,
            "RIGHT": self.default_clear_m,
        }

        if us_distance_m is not None and us_distance_m > 0:
            zone_min["CENTER"] = min(zone_min["CENTER"], float(us_distance_m))

        ranked_p0: List[Tuple[float, float, Dict[str, Any]]] = []
        ranked_p1: List[Tuple[float, float, Dict[str, Any]]] = []
        ranked_p2: List[Tuple[float, float, Dict[str, Any]]] = []
        best_ttc = math.inf
        unknown_zones = set()

        for raw in obstacles:
            cls_name = str(_get_field(raw, "class_name", "vật cản"))
            if cls_name.strip().lower() in IGNORED_CLASSES:
                continue
            if not is_whitelisted_obstacle(cls_name):
                continue

            bbox = _get_field(raw, "bbox", None)
            zone = _get_field(raw, "zone", None)
            if not zone and bbox is not None:
                zone = map_corridor_zone(bbox, frame_width, self.left_ratio, self.right_ratio)
            elif not zone:
                lane = str(_get_field(raw, "lane", "center")).lower()
                zone = {"left": "LEFT", "right": "RIGHT"}.get(lane, "CENTER")
            zone = str(zone).upper()
            if zone not in zone_min:
                zone = "CENTER"

            dist_raw = _get_field(raw, "distance_m", None)
            dist_val = float(dist_raw) if (dist_raw is not None and math.isfinite(float(dist_raw))) else None
            if dist_val is not None and dist_val > 0:
                zone_min[zone] = min(zone_min[zone], dist_val)
            else:
                unknown_zones.add(zone)

            # Compute / reuse TTC
            closing_spd = _get_field(raw, "closing_speed_mps", None)
            ttc_field = _get_field(raw, "ttc_sec", _get_field(raw, "ttc_seconds", None))
            if closing_spd is not None:
                ttc = compute_ttc(dist_val, closing_spd, self.closing_speed_min_mps)
            elif ttc_field is not None and float(ttc_field) < 900.0:
                ttc = float(ttc_field)
            else:
                ttc = math.inf

            if ttc < best_ttc:
                best_ttc = ttc

            tid = int(_get_field(raw, "track_id", -1))
            entry = {
                "track_id": tid,
                "class_name": cls_name,
                "zone": zone,
                "distance_m": dist_val,
                "ultrasonic_measured": str(_get_field(raw, "source", "")).lower() in {
                    "ultrasonic_only", "ultrasonic_recalled", "fused_us+cam", "us_hold"
                },
                "ttc_sec": ttc,
            }

            # Classify P0 / P1 / P2
            if dist_val is not None and (ttc < self.ttc_urgent_sec and dist_val < self.ttc_urgent_max_dist_m):
                ranked_p0.append((ttc, dist_val, entry))
            elif zone == "CENTER" and dist_val is not None and dist_val < self.p0_us_dist_m:
                ranked_p0.append((ttc, dist_val, entry))
            elif (
                (zone == "CENTER" and dist_val is not None and self.p0_us_dist_m <= dist_val <= self.p1_center_max_m)
                or (ttc < self.ttc_warn_sec)
            ):
                ranked_p1.append((ttc, dist_val if dist_val is not None else 9.9, entry))
            elif zone in ("LEFT", "RIGHT") and (dist_val is None or dist_val <= self.p2_side_max_m):
                ranked_p2.append((ttc, dist_val if dist_val is not None else 9.9, entry))

        # Check raw ultrasonic P0 even if no tracked object
        us_p0 = (us_distance_m is not None and 0 < float(us_distance_m) < self.p0_us_dist_m)
        if us_p0 and not ranked_p0:
            ranked_p0.append((0.0, float(us_distance_m), {
                "track_id": -1,
                "class_name": "vật cản",
                "zone": "CENTER",
                "distance_m": float(us_distance_m),
                "ultrasonic_measured": True,
                "ttc_sec": math.inf,
            }))

        # Zone clearance evaluation
        zone_clear = {z: (d >= self.clear_dist_m) for z, d in zone_min.items()}
        for z in unknown_zones - {"CENTER"}:
            zone_clear[z] = False
        if zone_clear["CENTER"]:
            free_dir = "CENTER"
        elif zone_clear["LEFT"] and zone_clear["RIGHT"]:
            free_dir = "RIGHT" if zone_min["RIGHT"] >= zone_min["LEFT"] else "LEFT"
        elif zone_clear["RIGHT"]:
            free_dir = "RIGHT"
        elif zone_clear["LEFT"]:
            free_dir = "LEFT"
        else:
            free_dir = "STOP_OR_SLOW"

        zone_dist_rounded = {z: round(d, 2) for z, d in zone_min.items()}
        top_ttc_out = round(best_ttc, 2) if math.isfinite(best_ttc) else None

        # --- Priority P0 (Emergency) ---
        if ranked_p0:
            ranked_p0.sort(key=lambda x: (x[0], x[1]))
            top = ranked_p0[0][2]
            d = top["distance_m"]
            text = format_approach_phrase(
                top["class_name"], top["zone"], d,
                ultrasonic_measured=top["ultrasonic_measured"],
            )
            beep_iv = max(0.60, min(1.50, 0.45 + (d if d is not None else 0.5) * 1.0))
            speak = self._can_announce(top["track_id"], d if d is not None else 0.5, "P0", ts)
            return NavigationCue(
                priority="P0",
                text=text,
                beep_pattern="rapid",
                free_direction=free_dir,
                should_speak=speak,
                zone_distances=zone_dist_rounded,
                zone_clear=zone_clear,
                top_ttc_sec=top_ttc_out,
                top_track_id=top["track_id"],
                top_class=top["class_name"],
                top_zone=top["zone"],
                top_distance_m=round(d, 2) if d is not None else None,
                beep_interval_s=round(beep_iv, 2),
            )

        # --- Priority P1 (High warning + Free path suggestion) ---
        if ranked_p1:
            ranked_p1.sort(key=lambda x: (x[0], x[1]))
            top = ranked_p1[0][2]
            d = top["distance_m"]
            text = format_approach_phrase(
                top["class_name"], top["zone"], d,
                ultrasonic_measured=top["ultrasonic_measured"],
            )
            speak = self._can_announce(top["track_id"], d if d is not None else 1.5, "P1", ts)
            return NavigationCue(
                priority="P1",
                text=text,
                beep_pattern="warn" if free_dir == "STOP_OR_SLOW" else "none",
                free_direction=free_dir,
                should_speak=speak,
                zone_distances=zone_dist_rounded,
                zone_clear=zone_clear,
                top_ttc_sec=top_ttc_out,
                top_track_id=top["track_id"],
                top_class=top["class_name"],
                top_zone=top["zone"],
                top_distance_m=round(d, 2) if d is not None else None,
                beep_interval_s=0.6 if free_dir == "STOP_OR_SLOW" else 0.0,
            )

        # --- Priority P2 (Side obstacle info, longer cooldown) ---
        if ranked_p2:
            ranked_p2.sort(key=lambda x: (x[1], x[0]))
            top = ranked_p2[0][2]
            d = top["distance_m"]
            text = format_approach_phrase(
                top["class_name"], top["zone"], d,
                ultrasonic_measured=top["ultrasonic_measured"],
            )
            speak = self._can_announce(top["track_id"], d if d is not None else 2.0, "P2", ts)
            return NavigationCue(
                priority="P2",
                text=text,
                beep_pattern="none",
                free_direction=free_dir,
                should_speak=speak,
                zone_distances=zone_dist_rounded,
                zone_clear=zone_clear,
                top_ttc_sec=top_ttc_out,
                top_track_id=top["track_id"],
                top_class=top["class_name"],
                top_zone=top["zone"],
                top_distance_m=round(d, 2) if d is not None else None,
            )

        return NavigationCue(
            priority="NONE",
            text="",
            beep_pattern="none",
            free_direction=free_dir,
            should_speak=False,
            zone_distances=zone_dist_rounded,
            zone_clear=zone_clear,
            top_ttc_sec=top_ttc_out,
        )


def build_center_blocked_followup(zone_clear: Dict[str, bool], zone_distances: Optional[Dict[str, float]] = None) -> str:
    """Return follow-up navigation phrase ONLY when CENTER corridor is blocked (1-3m)."""
    left_ok = bool(zone_clear.get("LEFT", False))
    right_ok = bool(zone_clear.get("RIGHT", False))
    if left_ok and right_ok:
        zd = zone_distances or {}
        diff = float(zd.get("RIGHT", 0.0)) - float(zd.get("LEFT", 0.0))
        if abs(diff) < 0.3:
            return "Hai bên trống."
        return "Bên phải trống." if diff > 0 else "Bên trái trống."
    if left_ok:
        return "Bên trái trống."
    if right_ok:
        return "Bên phải trống."
    return "Hai bên hẹp, đi chậm."
