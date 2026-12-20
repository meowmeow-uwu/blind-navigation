#!/usr/bin/env python3
"""
generate_vi_audio_cache.py - Sinh sẵn bộ giọng đọc tiếng Việt .wav offline
==========================================================================
Dùng `edge-tts` (`vi-VN-HoaiMyNeural`, +5%) + `ffmpeg` (`loudnorm=I=-14:TP=-1:LRA=7`,
16kHz, mono WAV) để tạo bộ âm thanh tại `audio_cache/vi/`.
Trên Raspberry Pi 4 khi demo chỉ cần `aplay -q <file.wav>` -> 0ms trễ, ~0% CPU, 100% offline.

Cách chạy:
    pip install edge-tts
    python3 scripts/generate_vi_audio_cache.py
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
BLIND_NAV_ROOT = SCRIPT_DIR.parent
OUT_DIR = BLIND_NAV_ROOT / "audio_cache" / "vi"

VOICE = "vi-VN-HoaiMyNeural"
RATE = "+5%"

# Core object + direction combinations (matches fix_audio.md Section 3)
OBJECTS: List[Tuple[str, str]] = [
    ("nguoi", "Người"),
    ("xe_may", "Xe máy"),
    ("o_to", "Ô tô"),
    ("xe_dap", "Xe đạp"),
    ("xe_buyt", "Xe buýt"),
    ("xe_tai", "Xe tải"),
    ("cau_thang", "Cầu thang"),
    ("ho_ga", "Hố ga"),
    ("cot_dien", "Cột điện"),
    ("tu_dien", "Tủ điện"),
    ("lan_can", "Lan can"),
    ("coc_chan", "Cọc chắn"),
    ("thung_chan", "Thùng chắn"),
    ("thung_rac", "Thùng rác"),
    ("tru_nuoc", "Trụ nước"),
    ("ghe", "Ghế"),
    ("ghe_dai", "Ghế dài"),
    ("ban", "Bàn"),
    ("cua", "Cửa"),
    ("cay", "Cây"),
    ("chau_cay", "Chậu cây"),
    ("cho", "Chó"),
    ("vat_can", "Vật cản"),
]

LANES: List[Tuple[str, str]] = [
    ("truoc_mat", "trước mặt"),
    ("ben_trai", "bên trái"),
    ("ben_phai", "bên phải"),
]

FIXED_PHRASES: List[Tuple[str, str]] = [
    ("urgent_stop", "Dừng lại!"),
    ("free_left", "Bên trái trống"),
    ("free_right", "Bên phải trống"),
    ("all_blocked", "Hai bên hẹp, đi chậm"),
    ("sos_countdown", "Phát hiện té ngã! Lắc đầu để hủy trong 10 giây."),
    ("sos_cancelled", "Đã hủy cảnh báo"),
    ("sos_sent", "Đã gửi tín hiệu cấp cứu"),
    ("sos_repeat", "Đã phát hiện té ngã! Cần trợ giúp khẩn cấp!"),
    ("geofence_breach", "Cảnh báo! Bạn đã rời khỏi vùng an toàn."),
    ("geofence_repeat", "Cảnh báo! Bạn vẫn đang ngoài vùng an toàn."),
    ("geofence_recover", "Bạn đã quay lại vùng an toàn."),
]


def build_phrase_list() -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for obj_key, obj_vi in OBJECTS:
        for lane_key, lane_vi in LANES:
            items.append((f"{obj_key}_{lane_key}", f"{obj_vi} {lane_vi}"))
    items.extend(FIXED_PHRASES)
    return items


def convert_to_normalized_wav(mp3_path: Path, wav_path: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(mp3_path),
        "-ac", "1",
        "-ar", "16000",
        "-af", "loudnorm=I=-14:TP=-1:LRA=7",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)


async def generate_all(force: bool = False) -> None:
    try:
        import edge_tts
    except ImportError:
        print("ERROR: Chưa cài edge-tts. Chạy: pip install edge-tts", file=sys.stderr)
        sys.exit(1)

    if not shutil.which("ffmpeg"):
        print("ERROR: Chưa cài ffmpeg. Chạy: sudo apt install ffmpeg", file=sys.stderr)
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    phrases = build_phrase_list()
    print(f"Đang sinh {len(phrases)} file âm thanh tiếng Việt vào {OUT_DIR} (voice={VOICE}, rate={RATE})...")

    sem = asyncio.Semaphore(1)
    done = 0
    skipped = 0
    failed: List[str] = []

    with tempfile.TemporaryDirectory(prefix="blindnav_tts_") as tmpdir:
        tmp = Path(tmpdir)

        async def work(key: str, text: str) -> None:
            nonlocal done, skipped
            wav_path = OUT_DIR / f"{key}.wav"
            if wav_path.exists() and wav_path.stat().st_size > 1000 and not force:
                skipped += 1
                return
            mp3_path = tmp / f"{key}.mp3"
            async with sem:
                last_err = None
                for attempt in range(3):
                    try:
                        voice = VOICE if attempt < 2 else "vi-VN-NamMinhNeural"
                        comm = edge_tts.Communicate(text=text, voice=voice, rate=RATE)
                        await comm.save(str(mp3_path))
                        await asyncio.to_thread(convert_to_normalized_wav, mp3_path, wav_path)
                        done += 1
                        await asyncio.sleep(0.15)
                        return
                    except Exception as exc:
                        last_err = exc
                        await asyncio.sleep(0.8 * (attempt + 1))
                failed.append(f"{key}: {last_err}")

        for k, t in phrases:
            await work(k, t)

    print(f"Hoàn tất! Tạo mới: {done} | Bỏ qua: {skipped} | Lỗi: {len(failed)} | Thư mục: {OUT_DIR}")
    if failed:
        print("Các file lỗi (chạy lại script để tải bù):", "; ".join(failed[:5]))


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    asyncio.run(generate_all(force=force_flag))
