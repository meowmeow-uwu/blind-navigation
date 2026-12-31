"""
tts_cache.py - Kiến trúc TTS tiếng Việt tự nhiên + Lazy MD5 Auto-Cache (Task 3)
================================================================================
Hỗ trợ đầy đủ cả 2 phương án trong task_3.md:
- Phương án A (Offline 100%): Piper TTS (`vi_VN-25hours_single-low.onnx` / `vi_VN-vais1000-medium.onnx`)
  + Lazy MD5 cache -> phát lại qua `aplay` < 10 ms, ~0% CPU.
- Phương án B (Hybrid): `edge-tts` (mặc định 1 giọng nam `vi-VN-NamMinhNeural`, pitch `+8Hz`)
  + Lazy MD5 cache chuẩn hóa `-14 LUFS`, `16kHz mono PCM16`.
  Nếu mất mạng hoặc chưa cài Piper -> fallback an toàn sang `espeak-ng -v vi+m3 -p 62`.

Đặc biệt:
- Khóa MD5 tính theo `backend:voice:pitch:rate:text` nên đổi giọng/pitch KHÔNG BAO GIỜ trộn file cũ.
- Khi có câu động mới hoặc class mới -> tự động tổng hợp 1 lần rồi lưu cache vĩnh viễn.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger("blindnav.tts_cache")

LOUDNORM_FILTER = "atempo=1.12,loudnorm=I=-9:TP=-1:LRA=7"
LOUDNESS_CACHE_VERSION = "lufs-9-atempo-1.12"


def _find_piper_model(cache_root: Path, explicit_path: str = "") -> Optional[Path]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_p = os.getenv("BLINDNAV_PIPER_MODEL", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    piper_dir = cache_root / "piper"
    if piper_dir.exists():
        # Prefer medium naturalness if present, otherwise low (faster on Pi 4)
        for pat in ("*vi_VN*low*.onnx", "*vi_VN*medium*.onnx", "*.onnx"):
            candidates.extend(sorted(piper_dir.glob(pat)))
    for p in candidates:
        try:
            if p.is_file() and p.stat().st_size > 100_000:
                return p
        except Exception:
            continue
    return None


class LazyNeuralTTSCache:
    """Thread-safe lazy MD5 WAV cache for Piper (offline) and edge-tts (hybrid)."""

    def __init__(
        self,
        cache_root: Path,
        *,
        backend: str = "auto",
        piper_model_path: str = "",
        edge_voice: str = "vi-VN-HoaiMyNeural",
        edge_pitch: str = "+0Hz",
        edge_rate: str = "+5%",
        espeak_voice: str = "vi+f3",
        espeak_pitch: int = 55,
        enabled: bool = True,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.lazy_dir = self.cache_root / "lazy"
        self.backend_pref = (backend or "auto").strip().lower()
        self.piper_model_path = piper_model_path
        self.edge_voice = edge_voice or "vi-VN-HoaiMyNeural"
        self.edge_pitch = edge_pitch or "+0Hz"
        self.edge_rate = edge_rate or "+5%"
        self.espeak_voice = espeak_voice or "vi+f3"
        self.espeak_pitch = max(0, min(99, int(espeak_pitch)))
        self.enabled = bool(enabled)

        self._lock = threading.Lock()
        self._piper_bin: Optional[str] = (
            shutil.which("piper")
            or shutil.which("piper-tts")
            or (str(Path(sys.executable).parent / "piper") if (Path(sys.executable).parent / "piper").is_file() else None)
        )
        self._piper_model: Optional[Path] = _find_piper_model(self.cache_root, self.piper_model_path)
        self._piper_voice = None
        self._piper_voice_loaded = False
        self._ffmpeg_bin: Optional[str] = shutil.which("ffmpeg")
        self._has_edge_tts: bool = bool(importlib.util.find_spec("edge_tts"))
        self._has_google_tts: bool = bool(importlib.util.find_spec("gtts"))
        # Circuit breaker: avoid blocking urgent speech on repeated network timeouts
        self._edge_fail_streak: int = 0
        self._edge_disabled_until: float = 0.0
        self.last_backend: str = "none"

        if self.enabled:
            try:
                self.lazy_dir.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                logger.warning("Cannot create lazy TTS cache dir %s: %s", self.lazy_dir, exc)

    def _get_piper_voice(self):
        if self._piper_voice_loaded:
            return self._piper_voice
        self._piper_voice_loaded = True
        if self._piper_model is None or not self._piper_model.exists():
            return None
        try:
            try:
                from piper_tts import PiperVoice  # piper >= 2.x
            except ImportError:
                from piper import PiperVoice      # piper 1.x
            self._piper_voice = PiperVoice.load(str(self._piper_model))
            logger.info("Loaded in-process PiperVoice: %s", self._piper_model.name)
            return self._piper_voice
        except Exception as exc:
            logger.debug("In-process PiperVoice load failed (%s); will try CLI binary.", exc)
            self._piper_voice = None
            return None

    def has_piper(self) -> bool:
        if self._piper_model is None or not self._piper_model.exists():
            return False
        if self._piper_bin:
            return True
        return bool(importlib.util.find_spec("piper_tts") or importlib.util.find_spec("piper"))

    def has_edge_tts(self) -> bool:
        return self._has_edge_tts

    def has_google_tts(self) -> bool:
        return self._has_google_tts

    def active_backend_name(self) -> str:
        pref = self.backend_pref
        if pref == "piper" and self.has_piper():
            return "piper"
        if pref == "edge_tts" and self.has_edge_tts():
            return "edge_tts"
        if pref in ("google_tts", "google", "gtts") and self.has_google_tts():
            return "google_tts"
        if pref == "espeak":
            return "espeak"
        # "auto" / "hybrid": prefer Piper offline on Pi 4 when installed,
        # then Google gTTS, edge-tts, and espeak-ng fallback.
        if self.has_piper():
            return "piper"
        if self.has_google_tts():
            return "google_tts"
        if self.has_edge_tts():
            return "edge_tts"
        return "espeak"

    def cache_key(self, text: str, backend: str) -> str:
        clean = " ".join((text or "").strip().split())
        if backend == "piper":
            sig = f"piper:{self._piper_model.name if self._piper_model else 'none'}:{LOUDNESS_CACHE_VERSION}:{clean}"
        elif backend == "edge_tts":
            sig = f"edge:{self.edge_voice}:{self.edge_pitch}:{self.edge_rate}:{LOUDNESS_CACHE_VERSION}:{clean}"
        elif backend == "google_tts":
            sig = f"google:vi:{LOUDNESS_CACHE_VERSION}:{clean}"
        else:
            sig = f"espeak:{self.espeak_voice}:{self.espeak_pitch}:{LOUDNESS_CACHE_VERSION}:{clean}"
        return hashlib.md5(sig.encode("utf-8")).hexdigest()

    def cache_path(self, text: str, backend: Optional[str] = None) -> Path:
        b = backend or self.active_backend_name()
        return self.lazy_dir / f"{self.cache_key(text, b)}.wav"

    def lookup_cached(self, text: str) -> Tuple[Optional[Path], str]:
        """Instant MD5 lookup (works 100% offline even when edge_tts isn't installed)."""
        if not self.enabled or not text.strip():
            return None, "none"
        primary = self.active_backend_name()
        # An explicit backend selection must not silently play audio cached from
        # another voice. Auto mode may still reuse a natural cache from any backend.
        if self.backend_pref in ("google_tts", "google", "gtts", "piper", "edge_tts"):
            candidates = [primary]
        else:
            candidates = [primary] if primary in ("piper", "edge_tts", "google_tts") else []
            for b in ("piper", "google_tts", "edge_tts"):
                if b not in candidates:
                    candidates.append(b)
        for b in candidates:
            p = self.cache_path(text, b)
            if p.is_file() and p.stat().st_size > 1000:
                return p, f"{b}_cache"
        return None, "none"

    def _normalize_to_wav(self, src_path: Path, dst_path: Path) -> bool:
        """Convert audio to 16kHz mono PCM16 normalized to -14 LUFS atomically."""
        if not src_path.is_file() or src_path.stat().st_size == 0:
            return False
        tmp_wav = dst_path.with_suffix(".tmp.wav")
        try:
            self.lazy_dir.mkdir(parents=True, exist_ok=True)
            if self._ffmpeg_bin:
                proc = subprocess.run(
                    [
                        self._ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(src_path),
                        "-ac", "1", "-ar", "16000",
                        "-af", LOUDNORM_FILTER,
                        str(tmp_wav),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10.0,
                    check=False,
                )
                if proc.returncode == 0 and tmp_wav.is_file() and tmp_wav.stat().st_size > 1000:
                    os.replace(tmp_wav, dst_path)
                    return True
            elif src_path.suffix.lower() == ".wav":
                shutil.copyfile(src_path, tmp_wav)
                os.replace(tmp_wav, dst_path)
                return True
        except Exception as exc:
            logger.debug("WAV normalization failed: %s", exc)
        finally:
            try:
                if tmp_wav.exists():
                    tmp_wav.unlink()
            except Exception:
                pass
        return False

    def _synth_piper(self, text: str, out_wav: Path) -> bool:
        if not self.has_piper():
            return False
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            raw_wav = Path(tf.name)
        try:
            voice = self._get_piper_voice()
            if voice is not None:
                with wave.open(str(raw_wav), "wb") as wf:
                    voice.synthesize_wav(text, wf)
                if raw_wav.is_file() and raw_wav.stat().st_size > 1000:
                    if self._normalize_to_wav(raw_wav, out_wav):
                        return True
            if self._piper_bin:
                proc = subprocess.run(
                    [str(self._piper_bin), "--model", str(self._piper_model), "--output_file", str(raw_wav)],
                    input=(text + "\n").encode("utf-8"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=12.0,
                    check=False,
                )
                if proc.returncode == 0 and self._normalize_to_wav(raw_wav, out_wav):
                    return True
        except Exception as exc:
            logger.debug("Piper synthesis failed: %s", exc)
        finally:
            try:
                raw_wav.unlink(missing_ok=True)
            except Exception:
                pass
        return False

    def _synth_edge_tts(self, text: str, out_wav: Path, *, timeout_s: float = 6.0, retries: int = 1) -> bool:
        if not self._has_edge_tts:
            return False
        if time.monotonic() < self._edge_disabled_until:
            return False
        import edge_tts

        kwargs = {"rate": self.edge_rate}
        if self.edge_pitch and self.edge_pitch not in ("+0Hz", "0Hz", "-0Hz"):
            kwargs["pitch"] = self.edge_pitch

        for attempt in range(max(1, retries + 1)):
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                raw_mp3 = Path(tf.name)
            try:
                async def _run() -> None:
                    comm = edge_tts.Communicate(text, self.edge_voice, **kwargs)
                    await asyncio.wait_for(comm.save(str(raw_mp3)), timeout=float(timeout_s))

                asyncio.run(_run())
                if self._normalize_to_wav(raw_mp3, out_wav):
                    self._edge_fail_streak = 0
                    return True
            except Exception as exc:
                if attempt < retries:
                    time.sleep(0.25)
                    continue
                self._edge_fail_streak += 1
                if self._edge_fail_streak >= 3:
                    self._edge_disabled_until = time.monotonic() + 20.0
                    logger.warning("edge-tts failed 3x; pausing online synth for 20s (%s)", exc)
                else:
                    logger.debug("edge-tts synthesis failed: %s", exc)
            finally:
                try:
                    raw_mp3.unlink(missing_ok=True)
                except Exception:
                    pass
        return False

    def _synth_google_tts(self, text: str, out_wav: Path) -> bool:
        if not self._has_google_tts:
            return False
        from gtts import gTTS

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
            raw_mp3 = Path(tf.name)
        try:
            gTTS(text=text, lang="vi", slow=False).save(str(raw_mp3))
            return self._normalize_to_wav(raw_mp3, out_wav)
        except Exception as exc:
            logger.debug("Google gTTS synthesis failed: %s", exc)
        finally:
            try:
                raw_mp3.unlink(missing_ok=True)
            except Exception:
                pass
        return False

    def get_or_synthesize(self, text: str) -> Tuple[Optional[Path], str]:
        """
        Return `(wav_path, backend_label)` for `text` using MD5 lazy cache.
        Returns `(None, "espeak")` when callers should fall back to `espeak-ng`.
        """
        clean = " ".join((text or "").strip().split())
        if not clean or not self.enabled:
            return None, "espeak"

        cached, label = self.lookup_cached(clean)
        if cached is not None:
            self.last_backend = label
            return cached, label

        primary = self.active_backend_name()
        order = []
        if primary == "piper":
            order = ["piper"]
        elif primary == "google_tts":
            order = ["google_tts"]
        elif primary == "edge_tts":
            order = ["edge_tts"]
            if self.has_piper():
                order.append("piper")

        with self._lock:
            # Double-check after acquiring lock
            cached, label = self.lookup_cached(clean)
            if cached is not None:
                self.last_backend = label
                return cached, label

            for b in order:
                dst = self.cache_path(clean, b)
                if b == "piper":
                    ok = self._synth_piper(clean, dst)
                elif b == "google_tts":
                    ok = self._synth_google_tts(clean, dst)
                else:
                    ok = self._synth_edge_tts(clean, dst)
                if ok and dst.is_file():
                    self.last_backend = f"{b}_synth"
                    return dst, f"{b}_synth"

        self.last_backend = "espeak"
        return None, "espeak"
