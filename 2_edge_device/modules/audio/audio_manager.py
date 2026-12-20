"""
audio_manager.py - Bộ điều phối âm thanh thích ứng đa giác quan (Adaptive Feedback)
==================================================================================
Hiện thực hoá toàn diện:
1. Yêu cầu 5: Giao tiếp thích ứng đa giác quan (Adaptive Audio-Haptic Feedback)
   - Phân tầng phản hồi rõ rệt:
     + Khoảng cách khẩn cấp (< 1.0m): Tiếng bíp dồn dập có tần số và nhịp độ tăng dần
       theo khoảng cách (hoặc lệnh ngắn "Dừng!"), triệt tiêu hoàn toàn câu nói dài dòng.
     + Khoảng cách dẫn hướng (1.5m - 3.0m): Giọng nói ngắn gọn 1-2 từ khóa ("Bàn trước mặt",
       "Cửa bên trái"), giữ sự thông thoáng cho thính giác của người dùng.
     + Khoảng cách an toàn (> 3.0m): Hoàn toàn im lặng.
2. Chống đè tiếng và chống loạn âm thanh 100% (Zero Audio Overlap):
   - Luồng phát âm thanh tuần tự hoá (Single Worker Queue), ngắt lập tức câu nói dẫn hướng
     khi có báo động khẩn cấp. Không bao giờ phát 2 âm thanh đè lên nhau.
   - Giãn cách tối thiểu giữa 2 câu nói dẫn hướng (cooldown >= 2.5s).
   - Tích hợp Web Dashboard với Web Audio API tổng hợp tiếng bíp không gián đoạn.
"""

import os
import sys
import io
import time
import math
import queue
import wave
import struct
import shutil
import hashlib
import tempfile
import platform
import threading
import subprocess
import json
import numpy as np
from typing import Optional, Dict, Set
from urllib.parse import urlparse, parse_qs
from http.server import HTTPServer, SimpleHTTPRequestHandler
from socketserver import ThreadingMixIn

IS_MAC = platform.system() == "Darwin"

# Tạo sẵn 3 file âm thanh beep ngắn 38ms tăng cao độ khi vật cản càng gần
BEEP_WAV_PATH = "/tmp/pbl6_short_beep.wav"
BEEP_WAV_FAR = "/tmp/pbl6_short_beep_far.wav"
BEEP_WAV_MID = "/tmp/pbl6_short_beep_mid.wav"
BEEP_WAV_NEAR = "/tmp/pbl6_short_beep_near.wav"


def _write_beep_wav(path: str, freq_hz: float, duration_s: float = 0.038, amp: float = 9200.0):
    sample_rate = 22050
    n_samples = int(sample_rate * duration_s)
    fade_n = max(1, int(sample_rate * 0.003))
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        for i in range(n_samples):
            env = 1.0
            if i < fade_n:
                env = i / fade_n
            elif i >= n_samples - fade_n:
                env = (n_samples - 1 - i) / fade_n
            val = int(amp * env * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            f.writeframes(struct.pack("<h", val))


def _create_local_beep_wav():
    """Tạo file wav tiếng bíp ngắn đã cân bằng độ lớn với giọng TTS."""
    try:
        _write_beep_wav(BEEP_WAV_PATH, 1400.0, duration_s=0.05, amp=9200.0)
        _write_beep_wav(BEEP_WAV_FAR, 1100.0, duration_s=0.038, amp=9200.0)
        _write_beep_wav(BEEP_WAV_MID, 1450.0, duration_s=0.038, amp=9200.0)
        _write_beep_wav(BEEP_WAV_NEAR, 1850.0, duration_s=0.036, amp=9200.0)
    except Exception:
        pass


def calc_beep_interval(distance_m: float, max_dist_m: float = 1.0) -> float:
    d = max(0.0, float(distance_m))
    hi = max(0.3, float(max_dist_m))
    ratio = min(1.0, d / hi)
    return round(max(0.07, min(0.85, 0.07 + 0.75 * (ratio ** 2))), 3)


def calc_beep_freq(distance_m: float, max_dist_m: float = 1.0) -> int:
    d = max(0.0, float(distance_m))
    hi = max(0.3, float(max_dist_m))
    ratio = min(1.0, d / hi)
    return int(round(1850.0 - 750.0 * ratio))


_create_local_beep_wav()

# Bảng dịch 1-2 từ khoá ngắn gọn cho người khiếm thị
LABEL_SHORT_VI = {
    "person": "Người",
    "chair": "Ghế",
    "dining table": "Bàn",
    "table": "Bàn",
    "stairs": "Cầu thang",
    "door": "Cửa",
    "pole": "Cột",
    "electrical pole": "Cột điện",
    "traffic sign": "Biển báo",
    "traffic cone": "Nón giao thông",
    "teraffic barrel": "Rào chắn",
    "guard rail": "Lan can",
    "dustbin": "Thùng rác",
    "manhole": "Nắp cống",
    "tree": "Cây",
    "bench": "Ghế đá",
    "fire hydrant": "Trụ cứu hỏa",
    "dog": "Chó",
    "bus": "Xe buýt",
    "truck": "Xe tải",
    "building": "Tòa nhà",
    "plant pot": "Chậu cây",
    "electrical box": "Tủ điện",
    "bicycle rack": "Giá xe đạp",
    "bottle": "Chai nước",
    "backpack": "Ba lô",
    "bike": "Xe đạp",
    "bicycle": "Xe đạp",
    "motorcycle": "Xe máy",
    "car": "Ô tô",
    "couch": "Ghế dài",
    "bed": "Giường",
    "tv": "Màn hình",
    "laptop": "Máy tính",
    "potted plant": "Chậu cây",
    "cup": "Cốc",
    "book": "Sách",
    "suitcase": "Vali",
    "handbag": "Túi xách",
    "umbrella": "Ô",
    "cell phone": "Điện thoại",
    "keyboard": "Bàn phím",
    "mouse": "Chuột máy tính",
    "refrigerator": "Tủ lạnh",
    "sink": "Bồn rửa",
    "toilet": "Bồn cầu",
    "oven": "Lò nướng",
    "microwave": "Lò vi sóng",
    "vật cản": "Vật cản"
}

LANE_SCENE_VI = {
    "center": "ở giữa",
    "left": "bên trái",
    "right": "bên phải"
}


def format_distance_vi(distance_m: float) -> str:
    r = round(max(0.05, float(distance_m)), 1)
    if r.is_integer():
        return f"{int(r)} mét"
    return f"{r:.1f}".replace(".", ",") + " mét"


def format_obstacle_distance_phrase(class_name: str, lane: str, distance_m: float, is_unlabeled: bool = False) -> str:
    cls_key = str(class_name).strip().lower()
    obj_vi = "vật cản" if (is_unlabeled or cls_key == "vật cản") else LABEL_SHORT_VI.get(cls_key, str(class_name).strip()).lower()
    lane_vi = LANE_SCENE_VI.get(lane, "ở giữa")
    return f"{obj_vi} {lane_vi} cách {format_distance_vi(distance_m)}"


def format_scene_phrase(class_name: str, lane: str, count: int, is_unlabeled: bool = False) -> str:
    cls_key = str(class_name).strip().lower()
    obj_vi = LABEL_SHORT_VI.get(cls_key, str(class_name).strip()).lower()
    lane_vi = LANE_SCENE_VI.get(lane, "ở giữa")
    if is_unlabeled or cls_key == "vật cản":
        return f"vật cản {lane_vi}"
    return f"{max(1, int(count))} {obj_vi} {lane_vi}"


class SceneSpeaker:
    def __init__(self, confirm_s: float = 0.25, absent_s: float = 3.0, drop_s: float = 2.0, max_dist_m: float = 5.0):
        self.confirm_s = max(0.0, float(confirm_s))
        self.absent_s = max(0.5, float(absent_s))
        self.drop_s = max(0.5, float(drop_s))
        self.max_dist_m = max(1.0, float(max_dist_m))
        self._groups: Dict[tuple, dict] = {}
        self._pending: Dict[tuple, dict] = {}
        self._seen_ids: Set[int] = set()

    def reset(self):
        self._groups.clear()
        self._pending.clear()
        self._seen_ids.clear()

    def update(self, obs_list: list, now: Optional[float] = None) -> list:
        ts = time.monotonic() if now is None else float(now)
        cur_groups: Dict[tuple, dict] = {}
        for o in (obs_list or []):
            dist = getattr(o, "distance_m", None)
            if dist is not None and dist > self.max_dist_m:
                continue
            cls_key = str(getattr(o, "class_name", "")).strip().lower()
            if not cls_key:
                continue
            lane = str(getattr(o, "lane", "center") or "center")
            if lane not in ("left", "center", "right"):
                lane = "center"
            tid = int(getattr(o, "track_id", -1))
            risk = float(getattr(o, "risk_score", 0.0) or 0.0)
            g_key = (cls_key, lane)
            g = cur_groups.get(g_key)
            if g is None:
                cur_groups[g_key] = {"count": 1, "ids": set() if tid == -1 else {tid}, "risk": risk, "unl": (tid == -1 or cls_key == "vật cản")}
            else:
                g["count"] += 1
                if tid != -1:
                    g["ids"].add(tid)
                if risk > g["risk"]:
                    g["risk"] = risk
                if tid == -1 or cls_key == "vật cản":
                    g["unl"] = True

        for k in [k for k, v in self._groups.items() if (ts - v["last_seen"] >= self.absent_s)]:
            del self._groups[k]
        for k in [k for k in self._pending if k not in cur_groups]:
            del self._pending[k]

        out = []
        for g_key, g in sorted(cur_groups.items(), key=lambda kv: kv[1]["risk"], reverse=True):
            cls_key, lane = g_key
            cnt = g["count"]
            ids = g["ids"]
            is_unl = g["unl"]
            st = self._groups.get(g_key)
            has_new = is_unl or any(tid not in self._seen_ids for tid in ids)
            if st is None:
                need_say = has_new
            elif cnt > st["count"] and has_new:
                need_say = True
            else:
                need_say = False
                st["last_seen"] = ts
                if ids:
                    self._seen_ids.update(ids)
                if cnt < st["count"]:
                    if st.get("low_since") is None:
                        st["low_since"] = ts
                    elif ts - st["low_since"] >= self.drop_s:
                        st["count"] = cnt
                        st["low_since"] = None
                else:
                    st["low_since"] = None
                continue

            if not need_say:
                if ids:
                    self._seen_ids.update(ids)
                self._groups[g_key] = {"count": cnt, "last_seen": ts, "low_since": None}
                continue

            pend = self._pending.get(g_key)
            if pend is None or pend["count"] != cnt:
                self._pending[g_key] = {"count": cnt, "since": ts}
                if self.confirm_s > 0.0:
                    continue
            elif ts - pend["since"] < self.confirm_s:
                continue

            del self._pending[g_key]
            self._groups[g_key] = {"count": cnt, "last_seen": ts, "low_since": None}
            if ids:
                self._seen_ids.update(ids)
            if len(self._seen_ids) > 500:
                self._seen_ids = set(ids)
            out.append(format_scene_phrase(cls_key, lane, cnt, is_unlabeled=is_unl))
        return out

def _default_tts_cache_dir() -> str:
    cand = os.path.join(os.path.expanduser("~"), ".cache", "pbl6_tts_cache")
    try:
        os.makedirs(cand, exist_ok=True)
        return cand
    except Exception:
        fb = os.path.join(tempfile.gettempdir(), "pbl6_tts_cache")
        os.makedirs(fb, exist_ok=True)
        return fb


TTS_CACHE_DIR = _default_tts_cache_dir()


def boost_ptt_pcm16(raw_pcm: bytes, prev_gain: float = 4.0, target_rms: float = 0.62) -> tuple[bytes, float]:
    """Khuếch đại mạnh giọng nói micro PTT (to nhất hệ thống, hơn cả TTS và bíp) kèm giới hạn mềm."""
    if not raw_pcm or len(raw_pcm) < 2:
        return raw_pcm, prev_gain
    arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size == 0:
        return raw_pcm, prev_gain
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 0.003:
        return raw_pcm, prev_gain
    active = arr[np.abs(arr) > 0.004]
    a_rms = float(np.sqrt(np.mean((active if active.size > 0 else arr) ** 2)))
    desired = min(22.0, max(1.0, float(target_rms) / max(1e-4, a_rms)))
    gain = (0.55 * prev_gain + 0.45 * desired) if desired < prev_gain else (0.70 * prev_gain + 0.30 * desired)
    gain = max(1.0, min(22.0, gain))
    boosted = arr * gain
    boosted = np.tanh(boosted * 1.45) / float(np.tanh(1.45)) * 0.98
    out = (np.clip(boosted, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    return out, gain


def normalize_pcm16(raw_pcm: bytes, target_rms: float = 0.34, volume_pct: int = 100) -> bytes:
    """Chuẩn hóa độ lớn RMS đồng đều, giới hạn mềm để giọng rõ và không rè."""
    if not raw_pcm or len(raw_pcm) < 2:
        return raw_pcm
    arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size == 0:
        return raw_pcm
    active = arr[np.abs(arr) > 0.005]
    rms = float(np.sqrt(np.mean((active if active.size > 0 else arr) ** 2)))
    if rms > 1e-4:
        gain = min(12.0, float(target_rms) / rms)
        arr = arr * gain
    if float(np.max(np.abs(arr))) > 0.95:
        arr = np.tanh(arr) / float(np.tanh(1.0)) * 0.95
    vol_scale = max(0.0, min(1.0, float(volume_pct) / 100.0))
    arr = arr * vol_scale
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def normalize_wav_bytes(wav_bytes: bytes, target_rms: float = 0.34, volume_pct: int = 100) -> bytes:
    """Chuẩn hóa biên độ RMS cho dữ liệu WAV PCM16."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as rf:
            ch = rf.getnchannels()
            sw = rf.getsampwidth()
            fr = rf.getframerate()
            frames = rf.readframes(rf.getnframes())
        if sw != 2 or not frames:
            return wav_bytes
        norm = normalize_pcm16(frames, target_rms=target_rms, volume_pct=volume_pct)
        bio = io.BytesIO()
        with wave.open(bio, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(sw)
            wf.setframerate(fr)
            wf.writeframes(norm)
        return bio.getvalue()
    except Exception:
        return wav_bytes

LANE_SHORT_VI = {
    "center": "trước mặt",
    "left": "bên trái",
    "right": "bên phải"
}

HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PBL6 - Điều Hướng Khiếm Thị Thông Minh</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; text-align: center; padding: 12px; background: #121314; color: #e4e6eb; margin: 0; }
        .card { background: #1e1f21; border-radius: 12px; padding: 14px; margin: 12px auto; max-width: 660px; box-shadow: 0 4px 14px rgba(0,0,0,0.5); }
        .stream-box { width: 100%; max-width: 640px; border-radius: 8px; border: 2px solid #333; background: #000; }
        .btn-audio { font-size: 16px; font-weight: bold; padding: 12px 24px; border-radius: 8px; background: #28a745; color: white; border: none; cursor: pointer; transition: 0.2s; }
        .btn-audio.active { background: #dc3545; }
        .btn-test { font-size: 13px; font-weight: 600; padding: 8px 12px; margin: 3px; border-radius: 6px; border: none; cursor: pointer; color: white; }
        .btn-safe { background: #28a745; }
        .btn-warn { background: #ffc107; color: #111; }
        .btn-danger { background: #dc3545; }
        .btn-unlabeled { background: #6f42c1; }
        #status-box { margin-top: 10px; padding: 12px; border-radius: 8px; font-size: 18px; font-weight: bold; min-height: 24px; background: #2a2b2e; }
        .emergency-banner { background: #dc3545 !important; color: #fff !important; animation: pulse 0.5s infinite alternate; }
        @keyframes pulse { from { opacity: 0.85; } to { opacity: 1.0; } }
    </style>
</head>
<body>
    <h3 style="margin: 8px 0;">HỆ THỐNG ĐIỀU HƯỚNG KHIẾM THỊ (PBL6)</h3>
    
    <div class="card">
        <button id="btn-toggle" class="btn-audio" onclick="toggleAudio()">🔊 BẬT ÂM THANH TRÌNH DUYỆT</button>
        <div id="audio-hint" style="font-size: 12px; color: #888; margin-top: 6px;">(Bật khi xem từ điện thoại. Nếu chạy trên máy tính đang mở loa ngoài thì tắt để tránh vọng tiếng)</div>
        <div id="status-box">Hệ thống đang quan sát...</div>
    </div>

    <div class="card">
        <img class="stream-box" src="/video_feed" alt="Camera Stream" />
        <div style="margin-top: 12px;">
            <span style="font-size: 12px; color: #aaa;">MÔ PHỎNG CỰ LY CẢM BIẾN:</span><br/>
            <button class="btn-test btn-safe" onclick="sendDist(3.0)">[1] 3.0m (An toàn - Im lặng)</button>
            <button class="btn-test btn-warn" onclick="sendDist(2.0)">[2] 2.0m (Dẫn hướng 1-2 từ)</button>
            <button class="btn-test btn-danger" onclick="sendDist(0.5)">[3] 0.5m (🚨 KHẨN CẤP: Beep)</button>
            <button class="btn-test btn-unlabeled" onclick="sendDist(0.7)">[4] 0.7m (Vật cản vô hình)</button>
        </div>
    </div>

    <script>
        let audioEnabled = false;
        let audioCtx = null;
        let lastAlertId = -1;
        let nextBeepTime = 0;
        let beepInterval = 0;
        let beepFreq = 1400;
        let isEmergency = false;
        let activeUtterance = null;

        // Tải trước danh sách giọng nói tiếng Việt
        if ('speechSynthesis' in window) {
            window.speechSynthesis.onvoiceschanged = () => {
                window.speechSynthesis.getVoices();
            };
        }

        function initAudio() {
            if (!audioCtx) {
                audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            }
            if (audioCtx.state === 'suspended') {
                audioCtx.resume();
            }
        }

        function playWebBeep(freq = 1200, duration = 0.06) {
            if (!audioEnabled || !audioCtx) return;
            try {
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.type = 'sine';
                osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
                gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + duration);
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.start();
                osc.stop(audioCtx.currentTime + duration);
            } catch(e) {}
        }

        function speakGuidance(text) {
            if (!audioEnabled || !('speechSynthesis' in window)) return;
            try {
                window.speechSynthesis.cancel();
                const u = new SpeechSynthesisUtterance(text);
                const voices = window.speechSynthesis.getVoices();
                const viVoices = voices.filter(v => (v.lang && (v.lang.toLowerCase().startsWith('vi') || v.lang.toUpperCase().includes('VIE'))));
                const viFemale = viVoices.find(v => /hoaimy|linh|female|nu|nữ/i.test(v.name || '')) || viVoices[0];
                if (viFemale) {
                    u.voice = viFemale;
                }
                u.lang = 'vi-VN';
                u.rate = 0.98;
                u.pitch = 1.0;
                u.volume = 0.85;
                // Giữ reference toàn cục tránh Garbage Collector giải phóng sớm trên Chrome
                activeUtterance = u;
                u.onend = () => { activeUtterance = null; };
                u.onerror = () => { activeUtterance = null; };
                window.speechSynthesis.speak(u);
            } catch(e) {}
        }

        function toggleAudio() {
            initAudio();
            audioEnabled = !audioEnabled;
            const btn = document.getElementById('btn-toggle');
            if (audioEnabled) {
                btn.innerText = "🔇 TẮT ÂM THANH TRÌNH DUYỆT";
                btn.className = "btn-audio active";
                playWebBeep(1000, 0.1);
                speakGuidance("Âm thanh đã bật");
            } else {
                btn.innerText = "🔊 BẬT ÂM THANH TRÌNH DUYỆT";
                btn.className = "btn-audio";
                if ('speechSynthesis' in window) window.speechSynthesis.cancel();
            }
        }

        async function sendDist(v) {
            try { await fetch('/set_dist?val=' + v); } catch(e) {}
        }

        // Vòng lặp phát tiếng bíp khẩn cấp chuẩn thời gian (Yêu cầu 5)
        setInterval(() => {
            const now = Date.now();
            if (isEmergency && audioEnabled && now >= nextBeepTime && beepInterval > 0) {
                playWebBeep(beepFreq || 1400, 0.04);
                nextBeepTime = now + (beepInterval * 1000);
            }
        }, 20);

        // Polling trạng thái cảnh báo từ Server (Không nghẽn luồng video)
        setInterval(async () => {
            try {
                const res = await fetch('/alert?t=' + Date.now());
                if (!res.ok) return;
                const data = await res.json();
                const box = document.getElementById('status-box');

                if (data.mode === 'emergency') {
                    isEmergency = true;
                    beepInterval = data.interval || 0.25;
                    beepFreq = data.freq || 1400;
                    box.innerText = "🚨 " + data.text + " (" + data.distance + "m)";
                    box.className = "emergency-banner";
                } else {
                    isEmergency = false;
                    box.className = "";
                    if (data.mode === 'guidance') {
                        box.innerText = "🔊 " + data.text;
                        if (data.id !== lastAlertId) {
                            lastAlertId = data.id;
                            speakGuidance(data.text);
                        }
                    } else {
                        box.innerText = "Đường đi thông thoáng";
                    }
                }
            } catch(e) {}
        }, 150);
    </script>
</body>
</html>
"""


class VoiceRequestHandler(SimpleHTTPRequestHandler):
    manager_instance = None

    def log_message(self, format, *args):
        return  # Tắt log HTTP spam

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
        elif parsed.path == '/alert':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            payload = self.manager_instance.get_alert_state()
            self.wfile.write(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        elif parsed.path == '/telemetry':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            payload = self.manager_instance.get_telemetry()
            self.wfile.write(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        elif parsed.path == '/telemetry':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            payload = self.manager_instance.get_telemetry()
            self.wfile.write(json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        elif parsed.path == '/set_dist':
            query = parse_qs(parsed.query)
            if 'val' in query and self.manager_instance.dist_callback:
                try:
                    val = float(query['val'][0])
                    self.manager_instance.dist_callback(val)
                except ValueError:
                    pass
            self.send_response(200)
            self.send_header('Content-type', 'text/plain')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(b'OK')
        elif parsed.path == '/video_feed':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.send_header('Connection', 'close')
            self.end_headers()
            try:
                # Bật TCP_NODELAY truyền tức thì không gom gói để giảm lag tối đa
                import socket
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass

            try:
                last_sent_id = -1
                while getattr(self.manager_instance, 'is_running', True):
                    frame_id, jpeg_bytes = self.manager_instance.get_jpeg_frame_with_id()
                    if jpeg_bytes is not None and frame_id != last_sent_id:
                        self.wfile.write(b'--frame\r\n'
                                         b'Content-Type: image/jpeg\r\n\r\n' + jpeg_bytes + b'\r\n')
                        self.wfile.flush()
                        last_sent_id = frame_id
                    time.sleep(0.015)  # Polling nhanh để gửi ngay khi có khung hình mới
            except (BrokenPipeError, ConnectionResetError, Exception):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/tts':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length) if length > 0 else b'{}'
                obj = json.loads(raw.decode('utf-8'))
                txt = str(obj.get('text', '')).strip()
                ok = self.manager_instance.speak_priority(txt) if txt else False
                self.send_response(200 if ok else 400)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"ok": ok, "text": txt}, ensure_ascii=False).encode('utf-8'))
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(json.dumps({"ok": False, "error": str(e)}).encode('utf-8'))
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/tts':
            try:
                length = int(self.headers.get('Content-Length', '0'))
                raw = self.rfile.read(length) if length > 0 else b'{}'
                obj = json.loads(raw.decode('utf-8'))
                txt = str(obj.get('text', '')).strip()
                ok = self.manager_instance.speak_priority(txt) if txt else False
                self.send_response(200 if ok else 400)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"ok": ok, "text": txt}, ensure_ascii=False).encode('utf-8'))
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(json.dumps({"ok": False, "error": str(e)}).encode('utf-8'))
        else:
            self.send_error(404)


class ReusableThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Máy chủ HTTP đa luồng (Multi-threaded) chống nghẽn luồng video feed."""
    daemon_threads = True
    allow_reuse_address = True


class AudioManager:
    """
    Quản lý phản hồi thích ứng đa giác quan & chống chồng chéo âm thanh (Zero Audio Overlap).
    """

    def __init__(self, port: int = 8080, guidance_cooldown_s: float = 2.5, enable_local_audio: bool = True, volume: int = 140):
        self.port = port
        self.guidance_cooldown_s = guidance_cooldown_s
        self.enable_local_audio = enable_local_audio
        self.volume = max(0, min(200, volume))

        self.is_emergency = False
        self.emergency_distance = 0.0
        self.beep_max_dist_m = 1.0
        self.last_beep_time = 0.0
        self._last_emergency_ts = 0.0
        self._beep_event = threading.Event()
        self.recognition_enabled = False
        self.speech_language = "vi"
        self.speech_rate = 155
        self.speaker_volume = 85
        self.beep_enabled = True
        self.tts_engine = "auto"
        self.tts_voice = "vi-VN-HoaiMyNeural"
        self.tts_gender = "female"
        self.tts_target_rms = 0.34
        self.ptt_target_rms = 0.62
        self._ptt_gain = 6.0
        self.piper_model = ""
        self._active_engine = "none"
        self._edge_mod = None
        self._edge_cli = None
        self._key_locks: Dict[str, threading.Lock] = {}
        self._synth_sem = threading.Semaphore(1)
        self._prefetch_lock = threading.Lock()
        self._prefetching_paths: Set[str] = set()
        self._scan_epoch = 0
        self._scan_lock = threading.Lock()
        self._scan_start_pending_epoch: Optional[int] = None
        self._scan_start_done = threading.Event()
        self._scan_start_done.set()
        _create_local_beep_wav()
        os.makedirs(TTS_CACHE_DIR, exist_ok=True)
        self._resolve_tts_engine()
        self._boost_system_volume()

        # Quản lý giọng nói dẫn hướng (Yêu cầu 3 & 5: Đọc 1 lần theo Track ID)
        self.announced_track_ids: Set[int] = set()
        self.last_voice_time = 0.0
        self.current_guidance_text = ""
        self.guidance_id = 0

        # Tiến trình âm thanh cục bộ đang chạy
        self._current_proc: Optional[subprocess.Popen] = None
        self._current_is_priority: bool = False
        self._current_allow_emg: bool = False
        self._proc_lock = threading.Lock()
        self._tts_cache_lock = threading.Lock()
        self._ptt_active: bool = False
        self._ptt_proc: Optional[subprocess.Popen] = None
        self._ptt_lock = threading.Lock()
        self._priority_until: float = 0.0
        self._ptt_active: bool = False
        self._ptt_proc: Optional[subprocess.Popen] = None
        self._ptt_lock = threading.Lock()
        self._priority_until: float = 0.0

        # Web Streaming Frame & Telemetry
        # Web Streaming Frame & Telemetry
        self._current_jpeg = None
        self._frame_id = 0
        self._frame_lock = threading.Lock()
        self._telemetry_lock = threading.Lock()
        self._telemetry = {}
        self._telemetry_lock = threading.Lock()
        self._telemetry = {}
        self.dist_callback = None
        self.is_running = True

        # Hàng đợi âm thanh tuần tự hoá (Serialized Audio Queue)
        self._speech_queue: queue.Queue = queue.Queue(maxsize=12)
        self._worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._worker_thread.start()
        self._beep_thread = threading.Thread(target=self._beep_loop, daemon=True)
        self._beep_thread.start()

        # Khởi chạy HTTP Server (Tự động chuyển port nếu 8080 đang bận)
        VoiceRequestHandler.manager_instance = self
        self.server = None
        for p in [self.port, self.port + 1, self.port + 2, 8888]:
            try:
                self.server = ReusableThreadingHTTPServer(('0.0.0.0', p), VoiceRequestHandler)
                self.port = p
                self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
                self.server_thread.start()
                print(f"[AUDIO MANAGER] Web Server & Audio Dashboard tại http://localhost:{self.port}")
                break
            except OSError as e:
                if e.errno == 98 or "already in use" in str(e).lower():
                    continue
                else:
                    break

        if self.server is None:
            print(f"[AUDIO MANAGER] ⚠️ Không thể mở Web Server trên cổng {self.port}. Vui lòng giải phóng port bằng: fuser -k {self.port}/tcp")

    def set_distance_callback(self, cb):
        self.dist_callback = cb

    def update_frame(self, frame_bgr):
        """Cập nhật frame cho Web Dashboard với nén tối ưu giảm độ trễ (Low Latency)."""
        if frame_bgr is None:
            return
        try:
            import cv2
            h, w = frame_bgr.shape[:2]
            # Resize nhẹ về bề rộng tối đa 480px để giảm tải mạng Wi-Fi và bộ đệm Chrome
            if w > 480:
                scale = 480.0 / w
                stream_frame = cv2.resize(frame_bgr, (480, int(h * scale)), interpolation=cv2.INTER_LINEAR)
            else:
                stream_frame = frame_bgr

            # Nén JPEG chất lượng 52%: Kích thước giảm từ ~45KB xuống ~12KB (giảm 73% băng thông)
            ret, buf = cv2.imencode('.jpg', stream_frame, [cv2.IMWRITE_JPEG_QUALITY, 52])
            if ret:
                with self._frame_lock:
                    self._current_jpeg = buf.tobytes()
                    self._frame_id += 1
        except Exception:
            pass

    def get_jpeg_frame(self):
        with self._frame_lock:
            return self._current_jpeg

    def get_jpeg_frame_with_id(self):
        with self._frame_lock:
            return self._frame_id, self._current_jpeg

    def update_telemetry(self, payload: dict):
        """Lưu trạng thái telemetry mới nhất để phục vụ HTTP GET /telemetry."""
        with self._telemetry_lock:
            self._telemetry = dict(payload)

    def get_telemetry(self) -> dict:
        with self._telemetry_lock:
            if self._telemetry:
                return dict(self._telemetry)
        return {"alert": self.get_alert_state()}

    def update_telemetry(self, payload: dict):
        """Lưu trạng thái telemetry mới nhất để phục vụ HTTP GET /telemetry."""
        with self._telemetry_lock:
            self._telemetry = dict(payload)

    def get_telemetry(self) -> dict:
        with self._telemetry_lock:
            if self._telemetry:
                return dict(self._telemetry)
        return {"alert": self.get_alert_state()}

    # =========================================================================
    # YÊU CẦU 5: PHẢN HỒI PHÂN TẦNG (KHẨN CẤP vs DẪN HƯỚNG)
    # =========================================================================

    def set_beep_max_distance(self, max_dist_m: float):
        self.beep_max_dist_m = max(0.3, float(max_dist_m))

    def trigger_emergency(self, distance_m: float):
        """
        KÊNH KHẨN CẤP (< ngưỡng siêu âm):
        - Ngắt câu dẫn hướng cũ (không ngắt thoại người thân hay thông báo nhận diện mới được phép).
        - Cập nhật cự ly và đánh thức luồng bíp tăng nhịp dần theo khoảng cách.
        """
        self.is_emergency = True
        self.emergency_distance = float(distance_m)
        self._last_emergency_ts = time.monotonic()

        if not self._current_is_priority and not getattr(self, "_current_allow_emg", False):
            self._preempt_speech()
        # 1. Ngắt câu dẫn hướng tự động (nhưng giữ lời nhắc/thoại từ người thân)
        if not self._current_is_priority:
            self._preempt_speech()

        self._beep_event.set()

    def clear_emergency(self):
        """Xoá trạng thái khẩn cấp khi cự ly đã an toàn."""
        self.is_emergency = False
        self._beep_event.set()

    def _pick_beep_wav(self, distance_m: float) -> str:
        ratio = min(1.0, max(0.0, float(distance_m)) / max(0.3, self.beep_max_dist_m))
        if ratio <= 0.35 and os.path.exists(BEEP_WAV_NEAR):
            return BEEP_WAV_NEAR
        if ratio <= 0.70 and os.path.exists(BEEP_WAV_MID):
            return BEEP_WAV_MID
        if os.path.exists(BEEP_WAV_FAR):
            return BEEP_WAV_FAR
        return BEEP_WAV_PATH

    def _beep_loop(self):
        """Luồng bíp chuyên biệt không chồng lấn, nhịp tăng dần khi siêu âm tiến gần."""
        last_play = 0.0
        while self.is_running:
            if not self.is_emergency:
                self._beep_event.wait(timeout=0.2)
                self._beep_event.clear()
                continue
            now_m = time.monotonic()
            if self._last_emergency_ts > 0.0 and (now_m - self._last_emergency_ts > 1.2):
                self.is_emergency = False
                continue
            if self._ptt_active or self._current_is_priority or (time.time() < self._priority_until):
                self._beep_event.wait(timeout=0.05)
                self._beep_event.clear()
                continue
            interval = calc_beep_interval(self.emergency_distance, self.beep_max_dist_m)
            rem = interval - (now_m - last_play)
            if rem > 0.005:
                self._beep_event.wait(timeout=min(rem, 0.05))
                self._beep_event.clear()
                continue
            last_play = time.monotonic()
            self.last_beep_time = time.time()
            self._play_local_beep_sync(self._pick_beep_wav(self.emergency_distance))

    def set_recognition_enabled(self, enabled: bool):
        """Bật/tắt giọng nói nhận diện vật cản (không tắt tiếng bíp khẩn cấp hay thoại người thân)."""
        self.recognition_enabled = bool(enabled)
        if not self.recognition_enabled:
            if not self._current_is_priority:
                self._preempt_speech()
            kept = []
            while True:
                try:
                    it = self._speech_queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(it, tuple) and it[1]:
                    kept.append(it)
            for it in kept:
                try:
                    self._speech_queue.put_nowait(it)
                except queue.Full:
                    break

    def _resolve_tts_engine(self):
        """Khóa cố định giọng nữ tiếng Việt rõ ràng (Piper/Edge-TTS/macOS Say), không dùng espeak."""
        req = (self.tts_engine or "auto").strip().lower()
        if req == "espeak":
            req = "auto"
        if IS_MAC and req in ("auto", "say"):
            self._active_engine = "say"
            return
        if req in ("auto", "piper"):
            p_bin = shutil.which("piper")
            m_path = self.piper_model
            if not m_path:
                v_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices")
                if os.path.isdir(v_dir):
                    for fn in sorted(os.listdir(v_dir)):
                        if fn.endswith(".onnx"):
                            m_path = os.path.join(v_dir, fn)
                            break
            if p_bin and m_path and os.path.isfile(m_path):
                self.piper_model = m_path
                self._active_engine = "piper"
                return
        if req in ("auto", "edge"):
            self._edge_mod = None
            try:
                import edge_tts
                self._edge_mod = edge_tts
            except Exception:
                self._edge_mod = None
            self._edge_cli = shutil.which("edge-tts")
            if (self._edge_mod is not None or self._edge_cli) and shutil.which("ffmpeg"):
                self._active_engine = "edge"
                return
        self._active_engine = "none"
        print("[TTS] ❌ Không tìm thấy engine giọng tiếng Việt rõ (edge-tts + ffmpeg hoặc piper). Đã tắt espeak.")

    def _cache_wav_path(self, text: str) -> str:
        key = f"{self._active_engine}|{self.tts_voice}|{text}"
        h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
        return os.path.join(TTS_CACHE_DIR, f"{h}.wav")

    def _get_key_lock(self, key: str) -> threading.Lock:
        with self._tts_cache_lock:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def _run_edge_tts_to_mp3(self, text: str, mp3_path: str, timeout_s: float = 15.0) -> bool:
        last_err = ""
        for attempt in range(3):
            if not self.is_running:
                return False
            try:
                if os.path.exists(mp3_path):
                    os.remove(mp3_path)
            except Exception:
                pass
            try:
                if self._edge_mod is not None:
                    import asyncio
                    async def _save():
                        comm = self._edge_mod.Communicate(text, self.tts_voice)
                        await asyncio.wait_for(comm.save(mp3_path), timeout=timeout_s)
                    asyncio.run(_save())
                    if os.path.isfile(mp3_path) and os.path.getsize(mp3_path) > 0:
                        return True
                    last_err = "empty output"
                elif self._edge_cli:
                    r = subprocess.run(
                        [self._edge_cli, "--voice", self.tts_voice, "--text", text, "--write-media", mp3_path],
                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s
                    )
                    if r.returncode == 0 and os.path.isfile(mp3_path) and os.path.getsize(mp3_path) > 0:
                        return True
                    last_err = r.stderr.decode("utf-8", errors="ignore").strip()[:120] or f"rc={r.returncode}"
                else:
                    return False
            except Exception as e:
                last_err = str(e).strip()[:140] or type(e).__name__
            if attempt < 2:
                time.sleep(0.5 if attempt == 0 else 1.2)
        print(f"[TTS] ⚠️ edge-tts thất bại cho '{text}': {last_err}")
        return False

    def _synthesize_wav(self, text: str) -> Optional[bytes]:
        """Sinh WAV PCM16 từ giọng tiếng Việt rõ ràng (không fallback espeak) và lưu cache bền vững."""
        raw_path = self._cache_wav_path(text)
        raw_wav = None
        if os.path.isfile(raw_path) and os.path.getsize(raw_path) > 44:
            try:
                with open(raw_path, "rb") as f:
                    raw_wav = f.read()
            except Exception:
                raw_wav = None
        if raw_wav is None:
            key_lock = self._get_key_lock(raw_path)
            with key_lock:
                if os.path.isfile(raw_path) and os.path.getsize(raw_path) > 44:
                    try:
                        with open(raw_path, "rb") as f:
                            raw_wav = f.read()
                    except Exception:
                        raw_wav = None
                if raw_wav is None:
                    tmp_out = f"{raw_path}.{threading.get_ident()}.tmp.wav"
                    if self._active_engine == "piper":
                        try:
                            p = subprocess.run(
                                ["piper", "--model", self.piper_model, "--output_file", tmp_out],
                                input=text.encode("utf-8"),
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE,
                                timeout=8.0,
                            )
                            if p.returncode == 0 and os.path.isfile(tmp_out) and os.path.getsize(tmp_out) > 44:
                                with open(tmp_out, "rb") as f:
                                    raw_wav = f.read()
                                os.replace(tmp_out, raw_path)
                            else:
                                print(f"[TTS] ⚠️ piper lỗi (rc={p.returncode})")
                        except Exception as e:
                            print(f"[TTS] ⚠️ piper exception ({e})")
                        finally:
                            if os.path.exists(tmp_out):
                                try:
                                    os.remove(tmp_out)
                                except Exception:
                                    pass
                    elif self._active_engine == "edge":
                        mp3_path = f"{raw_path}.{threading.get_ident()}.mp3"
                        try:
                            ok_mp3 = self._run_edge_tts_to_mp3(text, mp3_path, timeout_s=15.0)
                            if ok_mp3 and shutil.which("ffmpeg"):
                                rc = subprocess.run(
                                    ["ffmpeg", "-loglevel", "error", "-y", "-i", mp3_path,
                                     "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", tmp_out],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=10.0
                                )
                                if rc.returncode == 0 and os.path.isfile(tmp_out) and os.path.getsize(tmp_out) > 44:
                                    with open(tmp_out, "rb") as f:
                                        raw_wav = f.read()
                                    os.replace(tmp_out, raw_path)
                                else:
                                    print(f"[TTS] ⚠️ ffmpeg lỗi (rc={rc.returncode}): {rc.stderr.decode('utf-8', errors='ignore').strip()[:120]}")
                        finally:
                            for fp in (mp3_path, tmp_out):
                                if os.path.exists(fp):
                                    try:
                                        os.remove(fp)
                                    except Exception:
                                        pass
                    elif self._active_engine == "say":
                        try:
                            r = subprocess.run(
                                ["say", "-v", "Linh", "-r", "175", "-o", tmp_out, "--data-format=LEI16@22050", text],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8.0
                            )
                            if r.returncode == 0 and os.path.isfile(tmp_out) and os.path.getsize(tmp_out) > 44:
                                with open(tmp_out, "rb") as f:
                                    raw_wav = f.read()
                                os.replace(tmp_out, raw_path)
                        except Exception:
                            raw_wav = None
                        finally:
                            if os.path.exists(tmp_out):
                                try:
                                    os.remove(tmp_out)
                                except Exception:
                                    pass
        if not raw_wav:
            print(f"[TTS] ❌ Bỏ qua câu '{text}' (engine={self._active_engine})")
            return None
        return normalize_wav_bytes(raw_wav, target_rms=self.tts_target_rms, volume_pct=100)

    def _play_wav_bytes(self, wav_bytes: bytes, use_pw_fallback: bool = False):
        if not wav_bytes:
            return None
        tmp_wav = os.path.join(TTS_CACHE_DIR, f"_play_{threading.get_ident()}.wav")
        with open(tmp_wav, "wb") as f:
            f.write(wav_bytes)
        if IS_MAC:
            return subprocess.Popen(["afplay", "-q", "1", tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if use_pw_fallback and shutil.which("pw-play"):
            return subprocess.Popen(["pw-play", tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if shutil.which("aplay"):
            return subprocess.Popen(["aplay", "-q", tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if shutil.which("pw-play"):
            return subprocess.Popen(["pw-play", tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        print("[TTS] ❌ Không tìm thấy trình phát âm thanh (aplay / pw-play / afplay)")
        return None

    def announce_guidance(self, track_id: int, class_name: str, lane: str, distance_m: float, force: bool = False) -> bool:
        """
        KÊNH DẪN HƯỚNG (1.0m - 3.0m) (Yêu cầu 3 & 5):
        - Chỉ nói khi chế độ nhận diện (GPIO 12) đang BẬT.
        - Dùng 1-2 từ khoá ngắn gọn: [Vật] [Hướng] (ví dụ: "Bàn trước mặt", "Cột bên trái").
        - CHỈ NÓI ĐÚNG 1 LẦN cho mỗi Track ID, sau đó bám vết ngầm.
        - Cho phép phát lại nếu nguy cơ tăng cao đáng kể (force=True).
        - Giữ khoảng lặng tối thiểu giữa các lần nói (cooldown >= 2.5s).
        """
        if not self.recognition_enabled:
            return False
        if self.is_emergency or distance_m < 1.0:
            return False

        # YÊU CẦU 3: Đã đọc Track ID này rồi thì im lặng theo dõi ngầm (100% chống lặp), trừ khi force=True
        if track_id in self.announced_track_ids and not force:
            return False

        now = time.time()
        # Chống nói liến thoắng gây mệt mỏi nhận thức
        if now - self.last_voice_time < self.guidance_cooldown_s:
            return False

        # Đang có tiến trình nói đang chạy thì bỏ qua
        with self._proc_lock:
            if self._current_proc and self._current_proc.poll() is None:
                return False

        # Định dạng câu nói 1-2 từ khoá cực kỳ súc tích (chuẩn hóa chữ thường để khớp ROD-25)
        obj_name = LABEL_SHORT_VI.get(str(class_name).strip().lower(), str(class_name))
        lane_name = LANE_SHORT_VI.get(lane, "trước mặt")
        speech_text = f"{obj_name} {lane_name}"

        # Đánh dấu đã đọc và dọn dẹp bộ nhớ nếu lưu trữ quá nhiều
        self.announced_track_ids.add(track_id)
        if len(self.announced_track_ids) > 300:
            self.announced_track_ids = {track_id}
        self.last_voice_time = now
        self.guidance_id += 1
        self.current_guidance_text = speech_text

        print(f"🔊 [DẪN HƯỚNG #{self.guidance_id}] (Track ID {track_id}): '{speech_text}' ({distance_m:.1f}m)")

        # Đưa vào hàng đợi phát âm thanh tuần tự
        try:
            self._speech_queue.put_nowait((speech_text, False, False, self._current_scan_epoch()))
            return True
        except queue.Full:
            return False

    def warmup_phrases(self, phrases: list):
        if not self.enable_local_audio or not phrases:
            return
        def _warm():
            for txt in phrases:
                try:
                    self._synthesize_wav(str(txt))
                except Exception:
                    pass
        threading.Thread(target=_warm, daemon=True).start()

    def _prefetch_wav(self, text: str, epoch: Optional[int] = None) -> bool:
        if not self.enable_local_audio or not text:
            return False
        raw_path = self._cache_wav_path(text)
        if os.path.isfile(raw_path) and os.path.getsize(raw_path) > 44:
            return True
        with self._prefetch_lock:
            if raw_path in self._prefetching_paths:
                return True
            if self._prefetching_paths:
                return False
            self._prefetching_paths.add(raw_path)

        def _bg():
            acquired = False
            try:
                acquired = self._synth_sem.acquire(timeout=20.0)
                if not acquired:
                    return
                if epoch is not None and not self._is_current_scan(epoch):
                    return
                self._synthesize_wav(text)
            except Exception:
                pass
            finally:
                if acquired:
                    self._synth_sem.release()
                with self._prefetch_lock:
                    self._prefetching_paths.discard(raw_path)

        worker = threading.Thread(target=_bg, daemon=True, name="TTS-Prefetch")
        try:
            worker.start()
            return True
        except Exception:
            with self._prefetch_lock:
                self._prefetching_paths.discard(raw_path)
            return False

    def prefetch_scan_phrase(self, text: str) -> bool:
        """Warm one likely scan result while it is visible, before the user presses."""
        return self._prefetch_wav(text)

    def _current_scan_epoch(self) -> int:
        with self._scan_lock:
            return self._scan_epoch

    def _is_current_scan(self, scan_id: Optional[int]) -> bool:
        if scan_id is None:
            return True
        with self._scan_lock:
            return int(scan_id) == self._scan_epoch

    def _wait_for_scan_start(self, scan_id: Optional[int]) -> bool:
        if scan_id is None:
            return True
        while self.is_running and self._is_current_scan(scan_id):
            with self._scan_lock:
                pending = self._scan_start_pending_epoch == scan_id
            if not pending:
                return True
            self._scan_start_done.wait(timeout=0.05)
        return False

    def begin_scan(self, start_phrase: str = "Bắt đầu nhận diện") -> int:
        with self._scan_lock:
            self._scan_epoch += 1
            scan_id = self._scan_epoch
            self._scan_start_pending_epoch = scan_id
            self._scan_start_done.clear()
        self.speak_priority(start_phrase, log_tag="NÚT BẤM", scan_id=scan_id, play_async=True)
        return scan_id

    def enqueue_scan_phrase(self, text: str, scan_id: Optional[int] = None) -> bool:
        msg = (text or "").strip()
        if not msg:
            return False
        ep = self._current_scan_epoch() if scan_id is None else int(scan_id)
        if not self._is_current_scan(ep):
            return False
        self.last_voice_time = time.time()
        self.guidance_id += 1
        self.current_guidance_text = msg
        print(f"🔊 [TTS QUEUE #{self.guidance_id}] Đã xếp câu quét: '{msg}'")
        self._prefetch_wav(msg, epoch=ep)
        try:
            self._speech_queue.put_nowait((msg, False, True, ep))
            return True
        except queue.Full:
            return False

    def announce_scene(self, text: str, allow_during_emergency: bool = True) -> bool:
        msg = (text or "").strip()
        if not msg or not self.recognition_enabled:
            return False
        if not allow_during_emergency and self.is_emergency:
            return False
        self.last_voice_time = time.time()
        self.guidance_id += 1
        self.current_guidance_text = msg
        print(f"🔊 [NHẬN DIỆN #{self.guidance_id}]: '{msg}'")
        try:
            self._speech_queue.put_nowait((msg, False, bool(allow_during_emergency), self._current_scan_epoch()))
            return True
        except queue.Full:
            return False

    def speak_priority(
        self,
        text: str,
        log_tag: str = "NGƯỜI THÂN NHẮC",
        scan_id: Optional[int] = None,
        play_async: bool = False,
    ) -> bool:
        """Phát ngay lời nhắc thoại ưu tiên (nút bấm hoặc từ Web Dashboard)."""
        msg = (text or "").strip()
        if not msg:
            return False
        if scan_id is None:
            with self._scan_lock:
                self._scan_epoch += 1
                scan_id = self._scan_epoch
                self._scan_start_pending_epoch = None
                self._scan_start_done.set()
        elif not self._is_current_scan(scan_id):
            return False
        self._priority_until = time.time() + 4.0
        self.last_voice_time = time.time()
        self.guidance_id += 1
        self.current_guidance_text = msg
        print(f"📢 [{log_tag}]: '{msg}'")

        # Ngắt câu dẫn hướng cũ & làm trống hàng đợi để phát ngay lời nhắc mới
        self._preempt_speech()
        while True:
            try:
                self._speech_queue.get_nowait()
            except queue.Empty:
                break
        if play_async:
            threading.Thread(
                target=self._play_scan_start,
                args=(msg, int(scan_id)),
                name=f"ScanStartTTS-{scan_id}",
                daemon=True,
            ).start()
            return True
        try:
            self._speech_queue.put_nowait((msg, True, True, int(scan_id)))
            return True
        except queue.Full:
            return False

    def _play_scan_start(self, text: str, scan_id: int) -> None:
        """Play the latest scan acknowledgement without waiting behind stale TTS synthesis."""
        proc = None
        try:
            if not self.enable_local_audio or self._ptt_active:
                return
            wav_bytes = self._synthesize_wav(text)
            if not wav_bytes or not self._is_current_scan(scan_id):
                return
            with self._proc_lock:
                if not self._is_current_scan(scan_id) or self._ptt_active:
                    return
                self._current_is_priority = True
                self._current_allow_emg = True
                self._current_proc = self._play_wav_bytes(wav_bytes)
                proc = self._current_proc
            if proc:
                try:
                    proc.wait(timeout=6.0)
                except Exception:
                    self._stop_proc_if_current(proc)
        except Exception as exc:
            print(f"[TTS] ⚠️ Không phát được lời xác nhận lượt quét: {exc}")
        finally:
            with self._proc_lock:
                if self._current_proc is proc:
                    self._current_proc = None
                    self._current_is_priority = False
                    self._current_allow_emg = False
            with self._scan_lock:
                if self._scan_start_pending_epoch == scan_id:
                    self._scan_start_pending_epoch = None
                    self._priority_until = 0.0
                    self._scan_start_done.set()

    def start_ptt(self):
        """Mở luồng phát âm thanh trực tiếp (PCM16 16kHz) khi người thân nhấn giữ micro."""
        self._ptt_active = True
        self._ptt_gain = 6.0
        self._preempt_speech()
        if not self.enable_local_audio or not shutil.which("aplay"):
            return
        with self._ptt_lock:
            if self._ptt_proc is not None and self._ptt_proc.poll() is None:
                return
            try:
                self._ptt_proc = subprocess.Popen(
                    ["aplay", "-q", "-r", "16000", "-f", "S16_LE", "-c", "1", "-t", "raw"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._ptt_proc = None

    def feed_ptt_pcm(self, raw_pcm: bytes):
        """Khuếch đại mạnh và phát các gói PCM16 từ Web/Android ra loa Raspberry Pi."""
        if not self.enable_local_audio or not raw_pcm:
            return
        with self._ptt_lock:
            proc = self._ptt_proc
        if proc is None or proc.poll() is not None:
            self.start_ptt()
            with self._ptt_lock:
                proc = self._ptt_proc
        if proc is not None and proc.stdin is not None:
            try:
                loud_pcm, self._ptt_gain = boost_ptt_pcm16(
                    raw_pcm, prev_gain=self._ptt_gain, target_rms=self.ptt_target_rms
                )
                proc.stdin.write(loud_pcm)
                proc.stdin.flush()
            except Exception:
                self.stop_ptt()

    def stop_ptt(self):
        """Đóng luồng âm thanh Push-to-Talk."""
        self._ptt_active = False
        with self._ptt_lock:
            proc = self._ptt_proc
            self._ptt_proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def start_ptt(self):
        """Mở luồng phát âm thanh trực tiếp (PCM16 16kHz) khi người thân nhấn giữ micro."""
        self._ptt_active = True
        self._preempt_speech()
        if not self.enable_local_audio or not shutil.which("aplay"):
            return
        with self._ptt_lock:
            if self._ptt_proc is not None and self._ptt_proc.poll() is None:
                return
            try:
                self._ptt_proc = subprocess.Popen(
                    ["aplay", "-q", "-r", "16000", "-f", "S16_LE", "-c", "1", "-t", "raw"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._ptt_proc = None

    def feed_ptt_pcm(self, raw_pcm: bytes):
        """Đưa các gói PCM16 từ Web Dashboard ra loa Raspberry Pi."""
        if not self.enable_local_audio or not raw_pcm:
            return
        with self._ptt_lock:
            proc = self._ptt_proc
        if proc is None or proc.poll() is not None:
            self.start_ptt()
            with self._ptt_lock:
                proc = self._ptt_proc
        if proc is not None and proc.stdin is not None:
            try:
                proc.stdin.write(raw_pcm)
                proc.stdin.flush()
            except Exception:
                self.stop_ptt()

    def stop_ptt(self):
        """Đóng luồng âm thanh Push-to-Talk."""
        self._ptt_active = False
        with self._ptt_lock:
            proc = self._ptt_proc
            self._ptt_proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass

    # =========================================================================
    # QUẢN LÝ TIẾN TRÌNH ÂM THANH CỤC BỘ (ZERO OVERLAPPING GUARANTEE)
    # =========================================================================

    def _play_local_beep_sync(self, wav_path: str = BEEP_WAV_PATH):
        if not self.enable_local_audio or not self.beep_enabled or self.speaker_volume <= 0:
            return
        try:
            target = wav_path if os.path.exists(wav_path) else BEEP_WAV_PATH
            if IS_MAC and os.path.exists(target):
                subprocess.run(["afplay", "-q", "1", target],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.5)
            elif shutil.which("aplay") and os.path.exists(target):
                subprocess.run(["aplay", "-q", target],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.5)
            elif shutil.which("pw-play") and os.path.exists(target):
                subprocess.run(["pw-play", target],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.5)
            else:
                sys.stdout.write('\a')
                sys.stdout.flush()
        except Exception:
            pass

    def _play_local_beep(self):
        """Phát 1 tiếng bíp cục bộ trên máy tính/Raspberry Pi."""
        if not self.enable_local_audio or not self.beep_enabled or self.speaker_volume <= 0:
            return
        threading.Thread(target=self._play_local_beep_sync, daemon=True).start()

    def _boost_system_volume(self):
        """Đồng bộ âm lượng ALSA/PipeWire về đúng 1 mức thống nhất speaker_volume."""
        if not self.enable_local_audio or not (platform.system() == "Linux"):
            return
        self.set_system_volume(self.speaker_volume)

    def set_system_volume(self, volume_pct: int):
        """Áp dụng mức âm lượng loa thật trên Raspberry Pi qua PipeWire (wpctl) hoặc ALSA (amixer)."""
        pct = max(0, min(100, int(volume_pct)))
        self.speaker_volume = pct
        if not self.enable_local_audio:
            return
        try:
            if shutil.which("wpctl"):
                subprocess.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if pct == 0 else "0"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{pct / 100.0:.2f}"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if shutil.which("amixer"):
                state = "mute" if pct == 0 else "unmute"
                for ctrl in ("Master", "PCM", "Headphone", "Speaker"):
                    subprocess.run(["amixer", "sset", ctrl, f"{pct}%", state],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                for card_idx in (1, 2):
                    for ctrl in ("Master", "PCM", "Headphone", "Speaker"):
                        subprocess.run(["amixer", "-c", str(card_idx), "sset", ctrl, f"{pct}%", state],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except Exception:
            pass

    def apply_audio_config(self, audio_cfg: dict):
        """Cập nhật thông số âm thanh từ Web Dashboard hoặc config.yaml."""
        if not isinstance(audio_cfg, dict):
            return
        re_resolve = False
        if "language" in audio_cfg:
            self.speech_language = str(audio_cfg["language"] or "vi")
        if "rate" in audio_cfg:
            try:
                self.speech_rate = max(100, min(220, int(audio_cfg["rate"])))
            except Exception:
                pass
        if "beep_enabled" in audio_cfg:
            self.beep_enabled = bool(audio_cfg["beep_enabled"])
        if "tts_engine" in audio_cfg:
            self.tts_engine = str(audio_cfg["tts_engine"] or "auto")
            re_resolve = True
        if "tts_voice" in audio_cfg:
            self.tts_voice = str(audio_cfg["tts_voice"] or "vi-VN-HoaiMyNeural")
        if "tts_gender" in audio_cfg:
            self.tts_gender = str(audio_cfg["tts_gender"] or "female").lower()
            re_resolve = True
        if "tts_target_rms" in audio_cfg:
            try:
                self.tts_target_rms = max(0.10, min(0.55, float(audio_cfg["tts_target_rms"])))
            except Exception:
                pass
        if "ptt_target_rms" in audio_cfg:
            try:
                self.ptt_target_rms = max(0.30, min(0.85, float(audio_cfg["ptt_target_rms"])))
            except Exception:
                pass
        if "piper_model" in audio_cfg:
            self.piper_model = str(audio_cfg["piper_model"] or "")
            re_resolve = True
        if "speaker_volume" in audio_cfg:
            try:
                self.set_system_volume(int(audio_cfg["speaker_volume"]))
            except Exception:
                pass
        if re_resolve:
            self._resolve_tts_engine()

    def _boost_system_volume(self):
        """Tự động kích hoạt âm lượng ALSA lên 100% trên Raspberry Pi / Linux."""
        if not (platform.system() == "Linux") or not shutil.which("amixer"):
            return

        def _worker():
            controls = ["Master", "Headphone", "PCM", "Speaker"]
            for ctrl in controls:
                try:
                    subprocess.run(["amixer", "sset", ctrl, "100%", "unmute"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                except Exception:
                    pass
            # Quét card rời (ví dụ USB Audio tại card 1, 2)
            for card_idx in [1, 2]:
                for ctrl in controls:
                    try:
                        subprocess.run(["amixer", "-c", str(card_idx), "sset", ctrl, "100%", "unmute"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                    except Exception:
                        pass
        threading.Thread(target=_worker, daemon=True, name="AlsaBoostWorker").start()

    def set_system_volume(self, volume_pct: int):
        """Áp dụng mức âm lượng loa thật trên Raspberry Pi qua PipeWire (wpctl) hoặc ALSA (amixer)."""
        pct = max(0, min(100, int(volume_pct)))
        self.speaker_volume = pct
        if not self.enable_local_audio:
            return
        try:
            if shutil.which("wpctl"):
                subprocess.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{pct / 100.0:.2f}"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            elif shutil.which("amixer"):
                for ctrl in ("PCM", "Headphone", "Master"):
                    subprocess.run(["amixer", "sset", ctrl, f"{pct}%", "unmute"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except Exception:
            pass

    def apply_audio_config(self, audio_cfg: dict):
        """Cập nhật thông số âm thanh từ Web Dashboard hoặc config.yaml."""
        if not isinstance(audio_cfg, dict):
            return
        if "language" in audio_cfg:
            self.speech_language = str(audio_cfg["language"] or "vi")
        if "rate" in audio_cfg:
            try:
                self.speech_rate = max(100, min(260, int(audio_cfg["rate"])))
            except Exception:
                pass
        if "beep_enabled" in audio_cfg:
            self.beep_enabled = bool(audio_cfg["beep_enabled"])
        if "speaker_volume" in audio_cfg:
            try:
                self.set_system_volume(int(audio_cfg["speaker_volume"]))
            except Exception:
                pass

    def _preempt_speech(self):
        """Ngắt ngay tiến trình nói khi có sự kiện khẩn cấp."""
        with self._proc_lock:
            if self._current_proc and self._current_proc.poll() is None:
                try:
                    self._current_proc.terminate()
                except Exception:
                    pass
                self._current_proc = None
            self._current_is_priority = False
            self._current_allow_emg = False

    def _stop_proc_if_current(self, proc) -> None:
        """Stop one speech process without disturbing a newer utterance."""
        with self._proc_lock:
            if self._current_proc is not proc:
                return
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._current_proc = None
            self._current_is_priority = False
            self._current_allow_emg = False

    def _speech_worker(self):
        """Luồng chuyên trách phát âm thanh duy nhất để không bao giờ bị đè tiếng."""
        while self.is_running:
            try:
                item = self._speech_queue.get(timeout=0.2)
                item = self._speech_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            scan_id = None
            if isinstance(item, tuple) and len(item) >= 4:
                text, is_priority, allow_emg, scan_id = item[0], bool(item[1]), bool(item[2]), item[3]
            elif isinstance(item, tuple) and len(item) >= 3:
                text, is_priority, allow_emg = item[0], bool(item[1]), bool(item[2])
            elif isinstance(item, tuple):
                text, is_priority, allow_emg = item[0], bool(item[1]), False
            else:
                text, is_priority, allow_emg = item, False, False

            if not self.enable_local_audio or self._ptt_active:
                if is_priority:
                    self._priority_until = 0.0
                continue
            if not is_priority and not allow_emg and not self.recognition_enabled:
                continue
            if self.is_emergency and not is_priority and not allow_emg:
                continue
            if scan_id is not None and not self._wait_for_scan_start(scan_id):
                continue
            if scan_id is not None and not self._is_current_scan(scan_id):
                continue

            wav_bytes = self._synthesize_wav(text)
            if not wav_bytes:
                if is_priority:
                    self._priority_until = 0.0
                continue
            if scan_id is not None and not self._is_current_scan(scan_id):
                continue
            if not is_priority and (self._ptt_active or (not allow_emg and (not self.recognition_enabled or self.is_emergency))):
                continue

            if not self.enable_local_audio or self._ptt_active:
                continue
            if self.is_emergency and not is_priority:
                continue  # Bỏ qua dẫn hướng tự động khi đang khẩn cấp

            proc = None
            proc = None
            with self._proc_lock:
                if scan_id is not None and not self._is_current_scan(scan_id):
                    continue
                self._current_is_priority = is_priority
                self._current_allow_emg = allow_emg
                try:
                    self._current_proc = self._play_wav_bytes(wav_bytes)
                except Exception as e:
                    print(f"[TTS] ⚠️ Lỗi mở loa: {e}")
                    self._current_proc = None
                proc = self._current_proc
                proc = self._current_proc

            if proc:
            if proc:
                try:
                    rc = proc.wait(timeout=6.0)
                    if rc not in (0, -15, None) and proc.stderr:
                        err = proc.stderr.read().decode("utf-8", errors="ignore").strip()
                        print(f"[TTS] ⚠️ Phát âm lỗi (rc={rc}): {err[:140]}")
                        if (not IS_MAC) and shutil.which("pw-play"):
                            try:
                                fb = self._play_wav_bytes(wav_bytes, use_pw_fallback=True)
                                if fb:
                                    fb.wait(timeout=6.0)
                            except Exception:
                                pass
                except Exception:
                    self._stop_proc_if_current(proc)
            with self._proc_lock:
                if self._current_proc is proc:
                    self._current_proc = None
                    self._current_is_priority = False
                    self._current_allow_emg = False
                    if is_priority:
                        self._priority_until = 0.0
            if not is_priority:
                time.sleep(0.18)

    def get_alert_state(self) -> dict:
        """Đóng gói trạng thái gửi cho Web Dashboard."""
        if self.is_emergency:
            interval = calc_beep_interval(self.emergency_distance, self.beep_max_dist_m)
            return {
                "mode": "emergency",
                "text": "DỪNG LẠI!",
                "distance": round(self.emergency_distance, 2),
                "interval": round(interval, 2),
                "freq": calc_beep_freq(self.emergency_distance, self.beep_max_dist_m)
            }
        elif self.current_guidance_text and (time.time() - self.last_voice_time < 3.5):
            return {
                "mode": "guidance",
                "id": self.guidance_id,
                "text": self.current_guidance_text
            }
        else:
            return {
                "mode": "safe",
                "text": "An toàn"
            }

    def stop(self):
        self.is_running = False
        self._beep_event.set()
        self.stop_ptt()
        self.stop_ptt()
        self._preempt_speech()
        if self.server:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass

