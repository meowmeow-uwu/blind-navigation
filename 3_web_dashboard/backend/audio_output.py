"""Prepare playback copies with bounded gain without changing cached source audio."""
import hashlib
import logging
import os
import tempfile
import wave
from pathlib import Path

import numpy as np

logger = logging.getLogger("blindnav.audio")


def playback_wav(source: Path, volume: int, *, normalize: bool = True) -> Path:
    """Scale PCM16 playback to the requested volume, with bounded speech amplification."""
    volume = max(0, min(100, int(volume)))
    try:
        source = Path(source)
        stat = source.stat()
        key = hashlib.sha256(
            f"v1:{source.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{volume}:{normalize}".encode()
        ).hexdigest()
        cache = Path(tempfile.gettempdir()) / "blindnav_playback"
        cache.mkdir(parents=True, exist_ok=True)
        destination = cache / f"{key}.wav"
        if destination.is_file():
            return destination
        with wave.open(str(source), "rb") as reader:
            params = reader.getparams()
            if params.sampwidth != 2 or params.comptype != "NONE":
                logger.warning("Unsupported WAV format for volume adjustment: %s", source)
                raise ValueError("Unsupported WAV format for volume adjustment")
            samples = np.frombuffer(reader.readframes(params.nframes), dtype="<i2").astype(np.float64)
        peak = float(np.max(np.abs(samples))) if samples.size else 0
        gain = volume / 100.0
        if normalize and peak > 0:
            gain *= min(4.0, 0.92 * 32767 / peak)
        output = np.clip(np.rint(samples * gain), -32768, 32767).astype("<i2")
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".wav", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with wave.open(str(temporary), "wb") as writer:
                writer.setparams(params)
                writer.writeframes(output.tobytes())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination
    except (OSError, wave.Error, ValueError) as exc:
        logger.warning("Cannot prepare audio playback: %s", exc)
        raise
