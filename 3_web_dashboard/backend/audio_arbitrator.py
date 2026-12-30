"""audio_arbitrator.py - Single central audio coordinator for Blind Navigation.

Enforces strict A / B / C priority classes, TTL expiration, preemption,
and mutual exclusion between spoken TTS and emergency beeps so two audio
streams can never overlap and stale announcements are dropped.

Priority classes (from PBL demo specification):
  - Class A (EMERGENCY, rank 3):
      Fall SOS trigger/countdown, emergency sent confirmation, obstacle < 1.0m
      ("Dừng lại" once + escalating beep every 0.5-1.0s).
      Preempts Class B and Class C immediately.
  - Class B (IMPORTANT, rank 2):
      Caregiver remote message (text or voice), caregiver SOS acknowledgement
      ("Người thân đã nhận được tín hiệu"), SOS cancellation.
      Played sequentially; preempts Class C (guidance / VLM).
  - Class C (SUPPORT, rank 1):
      Navigation guidance (1-3m obstacle + free-path cue), VLM single-shot
      scene description. Plays only when no Class A or Class B item is active
      or waiting.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Dict, List, Optional


class AudioClass(IntEnum):
    """Priority tiers enforced by AudioArbitrator."""
    C_SUPPORT = 1
    B_IMPORTANT = 2
    A_EMERGENCY = 3


DEFAULT_TTL_S: Dict[AudioClass, float] = {
    AudioClass.A_EMERGENCY: 8.0,
    AudioClass.B_IMPORTANT: 30.0,
    AudioClass.C_SUPPORT: 3.0,
}

DEFAULT_MIN_GAP_S: Dict[AudioClass, float] = {
    AudioClass.A_EMERGENCY: 0.0,
    AudioClass.B_IMPORTANT: 0.25,
    AudioClass.C_SUPPORT: 0.6,
}

# Maps legacy priority labels in engine.py onto the strict A / B / C model.
PRIORITY_TO_CLASS: Dict[str, AudioClass] = {
    "emergency": AudioClass.A_EMERGENCY,
    "sos": AudioClass.A_EMERGENCY,
    "stop": AudioClass.A_EMERGENCY,
    "class_a": AudioClass.A_EMERGENCY,
    "priority": AudioClass.B_IMPORTANT,
    "caregiver": AudioClass.B_IMPORTANT,
    "sos_ack": AudioClass.B_IMPORTANT,
    "class_b": AudioClass.B_IMPORTANT,
    "guidance": AudioClass.C_SUPPORT,
    "vlm": AudioClass.C_SUPPORT,
    "normal": AudioClass.C_SUPPORT,
    "class_c": AudioClass.C_SUPPORT,
}


def resolve_audio_class(priority: str | AudioClass) -> AudioClass:
    if isinstance(priority, AudioClass):
        return priority
    return PRIORITY_TO_CLASS.get(str(priority or "").strip().lower(), AudioClass.C_SUPPORT)


def emergency_beep_interval(distance_m: Optional[float], max_dist_m: float = 1.0) -> float:
    """Return 0.14s..1.15s beep interval across warning zone (sharply faster as distance drops)."""
    hi_d = max(0.35, float(max_dist_m or 1.0))
    lo_d = 0.12
    hi_i = 1.15
    lo_i = 0.14
    if distance_m is None:
        return 0.60
    norm = max(0.0, min(1.0, (float(distance_m) - lo_d) / max(0.10, hi_d - lo_d)))
    interval = lo_i + (hi_i - lo_i) * (norm ** 1.8)
    return round(max(lo_i, min(hi_i, interval)), 2)


@dataclass
class AudioRequest:
    request_id: int
    text: str
    audio_class: AudioClass
    source: str
    ttl_s: float
    created_mono: float
    created_wall: float
    interrupt_same: bool = False
    kind: str = "speech"  # "speech" | "beep"
    tag: str = ""
    auto: bool = True

    def is_expired(self, now_mono: float) -> bool:
        return (now_mono - self.created_mono) > self.ttl_s


@dataclass
class ArbitrationDecision:
    accepted: bool
    action: str  # "play_now" | "preempt_and_play" | "queued" | "dropped"
    reason: str
    request_id: int = 0
    audio_class: Optional[AudioClass] = None


class AudioArbitrator:
    """Thread-safe single authority for all speaker and beep decisions."""

    def __init__(
        self,
        *,
        on_preempt: Optional[Callable[[], None]] = None,
        max_queue_size: int = 8,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.RLock()
        self._on_preempt = on_preempt
        self._max_queue_size = max(2, int(max_queue_size))
        self._clock = clock
        self._wall_clock = wall_clock

        self._seq: int = 0
        self._generation: int = 0
        self._active: Optional[AudioRequest] = None
        self._queue: List[AudioRequest] = []
        self._last_finished_mono: float = -100.0
        self._last_finished_class: Optional[AudioClass] = None

        # Obstacle <1m "Dừng lại" one-shot + beep cadence state
        self._emergency_zone_active: bool = False
        self._stop_phrase_spoken: bool = False
        self._last_beep_mono: float = -100.0
        self._last_drop_reason: str = ""

        # Lightweight counters for telemetry / debugging
        self._dropped_count: int = 0
        self._preempt_count: int = 0
        self._expired_count: int = 0

    def _prune_expired_unlocked(self, now: float) -> int:
        before = len(self._queue)
        self._queue = [req for req in self._queue if not req.is_expired(now)]
        expired = before - len(self._queue)
        if expired > 0:
            self._expired_count += expired
            self._dropped_count += expired
            self._last_drop_reason = "ttl_expired"
        return expired

    def _sort_queue_unlocked(self) -> None:
        # Highest class first; FIFO within same class.
        self._queue.sort(key=lambda r: (-int(r.audio_class), r.request_id))

    def _drop_lower_unlocked(self, min_class: AudioClass) -> None:
        kept = [r for r in self._queue if r.audio_class >= min_class]
        dropped = len(self._queue) - len(kept)
        if dropped > 0:
            self._dropped_count += dropped
            self._last_drop_reason = f"superseded_by_{min_class.name}"
        self._queue = kept

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def emergency_zone_active(self) -> bool:
        with self._lock:
            return self._emergency_zone_active

    def is_generation_current(self, gen: int) -> bool:
        with self._lock:
            return gen == self._generation

    def submit(
        self,
        text: str,
        priority: str | AudioClass,
        *,
        source: str = "system",
        ttl_s: Optional[float] = None,
        kind: str = "speech",
        tag: str = "",
        auto: bool = True,
        interrupt_same: bool = False,
    ) -> tuple[ArbitrationDecision, Optional[AudioRequest], int]:
        """Arbitrate an incoming speech or beep request.

        Returns (decision, immediate_request_or_None, generation).
        When action is "play_now" or "preempt_and_play", the caller owns
        playback of `immediate_request` and must call `finish(request_id)`
        when done.
        """
        clean = (text or "").strip()
        if not clean and kind == "speech":
            return (
                ArbitrationDecision(False, "dropped", "empty_text"),
                None,
                self.generation,
            )

        cls = resolve_audio_class(priority)
        now = self._clock()
        wall = self._wall_clock()
        eff_ttl = float(ttl_s if ttl_s is not None else DEFAULT_TTL_S[cls])
        # VLM descriptions are slightly longer to wait for inference + synthesis
        if tag == "vlm" and ttl_s is None:
            eff_ttl = 12.0

        preempt_cb: Optional[Callable[[], None]] = None
        with self._lock:
            self._prune_expired_unlocked(now)

            # Never queue Class C guidance while in an active <1m emergency zone.
            if self._emergency_zone_active and cls == AudioClass.C_SUPPORT:
                self._dropped_count += 1
                self._last_drop_reason = "emergency_zone_active"
                return (
                    ArbitrationDecision(False, "dropped", "emergency_zone_active", audio_class=cls),
                    None,
                    self._generation,
                )

            self._seq += 1
            req = AudioRequest(
                request_id=self._seq,
                text=clean,
                audio_class=cls,
                source=source,
                ttl_s=eff_ttl,
                created_mono=now,
                created_wall=wall,
                interrupt_same=interrupt_same,
                kind=kind,
                tag=tag,
                auto=auto,
            )

            # Case 1: Speaker is currently idle
            if self._active is None:
                # Respect minimum quiet gap only for Class C routine speech
                min_gap = DEFAULT_MIN_GAP_S[cls]
                if cls == AudioClass.C_SUPPORT and (now - self._last_finished_mono) < min_gap:
                    self._queue.append(req)
                    self._sort_queue_unlocked()
                    return (
                        ArbitrationDecision(True, "queued", "min_gap_wait", req.request_id, cls),
                        None,
                        self._generation,
                    )
                self._generation += 1
                self._active = req
                return (
                    ArbitrationDecision(True, "play_now", "idle", req.request_id, cls),
                    req,
                    self._generation,
                )

            # Case 2: Incoming request has strictly higher class (or explicit same-class interrupt)
            can_preempt = (cls > self._active.audio_class) or (
                interrupt_same and cls == self._active.audio_class and cls >= AudioClass.B_IMPORTANT
            )
            if can_preempt:
                # Drop queued requests that are lower than the new emergency/important alert
                if cls >= AudioClass.A_EMERGENCY:
                    self._drop_lower_unlocked(AudioClass.B_IMPORTANT)
                elif cls == AudioClass.B_IMPORTANT:
                    self._drop_lower_unlocked(AudioClass.B_IMPORTANT)
                self._generation += 1
                self._preempt_count += 1
                self._active = req
                preempt_cb = self._on_preempt
                gen_out = self._generation
                decision = ArbitrationDecision(True, "preempt_and_play", "higher_priority", req.request_id, cls)
            else:
                # Case 3: Active audio is higher or equal priority
                if cls == AudioClass.C_SUPPORT:
                    if self._active.audio_class > AudioClass.C_SUPPORT:
                        self._dropped_count += 1
                        self._last_drop_reason = "blocked_by_higher_class"
                        return (
                            ArbitrationDecision(False, "dropped", "blocked_by_higher_class", req.request_id, cls),
                            None,
                            self._generation,
                        )
                    # Class C keeps only the latest guidance/VLM item (never backlog old directions).
                    if tag == "vlm":
                        self._queue = [r for r in self._queue if r.audio_class != AudioClass.C_SUPPORT]
                    else:
                        if any(r.tag == "vlm" for r in self._queue):
                            self._dropped_count += 1
                            self._last_drop_reason = "vlm_pending"
                            return (
                                ArbitrationDecision(False, "dropped", "vlm_pending", req.request_id, cls),
                                None,
                                self._generation,
                            )
                        self._queue = [r for r in self._queue if r.audio_class != AudioClass.C_SUPPORT]
                elif cls == AudioClass.B_IMPORTANT:
                    # Caregiver / SOS ack messages play strictly sequentially; enforce bounded queue.
                    if len(self._queue) >= self._max_queue_size:
                        self._queue.pop(0)
                        self._dropped_count += 1
                else:
                    # Another Class A while Class A is active: keep latest in front (e.g. SOS overrides beep).
                    self._queue = [r for r in self._queue if not (r.audio_class == AudioClass.A_EMERGENCY and r.kind == "beep")]

                self._queue.append(req)
                self._sort_queue_unlocked()
                if len(self._queue) > self._max_queue_size:
                    self._queue = self._queue[: self._max_queue_size]
                return (
                    ArbitrationDecision(True, "queued", "lower_or_equal_active", req.request_id, cls),
                    None,
                    self._generation,
                )

        if preempt_cb is not None:
            try:
                preempt_cb()
            except Exception:
                pass
        return (decision, req, gen_out)

    def finish(self, request_id: int) -> tuple[Optional[AudioRequest], int]:
        """Mark active playback finished and return the next valid queued request."""
        now = self._clock()
        with self._lock:
            if self._active is not None and self._active.request_id == request_id:
                self._last_finished_mono = now
                self._last_finished_class = self._active.audio_class
                self._active = None
            self._prune_expired_unlocked(now)
            if self._active is not None or not self._queue:
                return None, self._generation

            # Do not play Class C queued items during emergency zone.
            while self._queue:
                nxt = self._queue.pop(0)
                if nxt.is_expired(now):
                    self._expired_count += 1
                    self._dropped_count += 1
                    self._last_drop_reason = "ttl_expired"
                    continue
                if self._emergency_zone_active and nxt.audio_class == AudioClass.C_SUPPORT:
                    self._dropped_count += 1
                    self._last_drop_reason = "emergency_zone_active"
                    continue
                self._generation += 1
                self._active = nxt
                return nxt, self._generation
            return None, self._generation

    def update_emergency_zone(
        self,
        active: bool,
        distance_m: Optional[float] = None,
        max_dist_m: float = 1.0,
    ) -> Dict[str, Any]:
        """Manage Priority 2 (<warning_dist): speak 'Dừng lại' once, then beep faster as obstacle nears.

        Returns dict: {speak_stop: bool, play_beep: bool, beep_interval_s: float}
        """
        now = self._clock()
        interval = emergency_beep_interval(distance_m, max_dist_m=max_dist_m) if active else 0.0
        with self._lock:
            if not active:
                self._emergency_zone_active = False
                self._stop_phrase_spoken = False
                self._last_beep_mono = -100.0
                return {"speak_stop": False, "play_beep": False, "beep_interval_s": 0.0}

            entered = not self._emergency_zone_active
            self._emergency_zone_active = True
            self._drop_lower_unlocked(AudioClass.B_IMPORTANT)

            if entered or not self._stop_phrase_spoken:
                self._stop_phrase_spoken = True
                # First beep follows 0.5-1.0s after "Dừng lại" finishes so they never overlap.
                self._last_beep_mono = now
                return {"speak_stop": True, "play_beep": False, "beep_interval_s": interval}

            # Do not fire beep while any speech (e.g. "Dừng lại" or SOS) is actively playing.
            if self._active is not None:
                return {"speak_stop": False, "play_beep": False, "beep_interval_s": interval}

            if (now - self._last_beep_mono) >= interval:
                self._last_beep_mono = now
                return {"speak_stop": False, "play_beep": True, "beep_interval_s": interval}

            return {"speak_stop": False, "play_beep": False, "beep_interval_s": interval}

    def can_play_beep(self) -> bool:
        """True only when no speech is currently occupying the speaker."""
        with self._lock:
            return self._active is None

    def clear_stale(self) -> int:
        with self._lock:
            return self._prune_expired_unlocked(self._clock())

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._prune_expired_unlocked(now)
            return {
                "active": (
                    {
                        "id": self._active.request_id,
                        "text": self._active.text,
                        "class": self._active.audio_class.name,
                        "source": self._active.source,
                        "kind": self._active.kind,
                        "tag": self._active.tag,
                    }
                    if self._active is not None
                    else None
                ),
                "queue_len": len(self._queue),
                "emergency_zone_active": self._emergency_zone_active,
                "dropped_count": self._dropped_count,
                "expired_count": self._expired_count,
                "preempt_count": self._preempt_count,
                "last_drop_reason": self._last_drop_reason,
                "generation": self._generation,
            }
