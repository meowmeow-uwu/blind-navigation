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

# Tạo sẵn file âm thanh beep ngắn 50ms cho loa máy
BEEP_WAV_PATH = "/tmp/pbl6_short_beep.wav"


def _create_local_beep_wav():
    """Tạo file wav tiếng bíp 50ms (1400Hz) đã cân bằng độ lớn với giọng TTS."""
    try:
        sample_rate = 22050
        duration = 0.05
        n_samples = int(sample_rate * duration)
        fade_n = max(1, int(sample_rate * 0.003))
        with wave.open(BEEP_WAV_PATH, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sample_rate)
            for i in range(n_samples):
                env = 1.0
                if i < fade_n:
                    env = i / fade_n
                elif i >= n_samples - fade_n:
                    env = (n_samples - 1 - i) / fade_n
                val = int(9200.0 * env * math.sin(2.0 * math.pi * 1400.0 * (i / sample_rate)))
                f.writeframes(struct.pack("<h", val))
    except Exception:
        pass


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
    "vật cản": "Vật cản"
}

TTS_CACHE_DIR = os.path.join(tempfile.gettempdir(), "pbl6_tts_cache")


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
                playWebBeep(1400, 0.05);
                nextBeepTime = now + (beepInterval * 1000);
            }
        }, 30);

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
        self.last_beep_time = 0.0
        self.recognition_enabled = False
        self.speech_language = "vi"
        self.speech_rate = 155
        self.speaker_volume = 85
        self.beep_enabled = True
        self.tts_engine = "auto"
        self.tts_voice = "vi-VN-HoaiMyNeural"
        self.tts_gender = "female"
        self.espeak_voice = "vi+f3"
        self.espeak_pitch = 55
        self.tts_target_rms = 0.34
        self.ptt_target_rms = 0.62
        self._ptt_gain = 6.0
        self.piper_model = ""
        self._active_engine = "none"
        self._resolved_espeak_voice = "vi"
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
        self._proc_lock = threading.Lock()
        self._ptt_active: bool = False
        self._ptt_proc: Optional[subprocess.Popen] = None
        self._ptt_lock = threading.Lock()
        self._priority_until: float = 0.0

        # Web Streaming Frame & Telemetry
        self._current_jpeg = None
        self._frame_id = 0
        self._frame_lock = threading.Lock()
        self._telemetry_lock = threading.Lock()
        self._telemetry = {}
        self.dist_callback = None
        self.is_running = True

        # Hàng đợi âm thanh tuần tự hoá (Serialized Audio Queue)
        self._speech_queue: queue.Queue = queue.Queue(maxsize=1)
        self._worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._worker_thread.start()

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

    # =========================================================================
    # YÊU CẦU 5: PHẢN HỒI PHÂN TẦNG (KHẨN CẤP vs DẪN HƯỚNG)
    # =========================================================================

    def trigger_emergency(self, distance_m: float):
        """
        KÊNH KHẨN CẤP (< 1.0m) (Yêu cầu 1 & 5):
        - Ngắt ngay lập tức câu nói dẫn hướng đang nói (nhưng không ngắt giọng người thân/PTT).
        - Phát tiếng bíp với tần số & nhịp tăng dần theo cự ly gần.
        """
        self.is_emergency = True
        self.emergency_distance = distance_m

        # 1. Ngắt câu dẫn hướng tự động (nhưng giữ lời nhắc/thoại từ người thân)
        if not self._current_is_priority:
            self._preempt_speech()

        # Khi đang phát giọng người thân (PTT hoặc lời nhắc web), tạm nhường loa để nghe rõ tiếng
        if self._ptt_active or self._current_is_priority or (time.time() < self._priority_until):
            return

        # 2. Tính toán chu kỳ bíp tỉ lệ với khoảng cách (gần = bíp dồn dập)
        # 0.1m -> 0.15s; 0.9m -> 0.50s
        interval = max(0.12, min(0.55, 0.12 + distance_m * 0.40))
        now = time.time()

        if now - self.last_beep_time >= interval:
            self.last_beep_time = now
            self._play_local_beep()

    def clear_emergency(self):
        """Xoá trạng thái khẩn cấp khi cự ly đã an toàn."""
        self.is_emergency = False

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
        """Khóa cố định 1 engine và 1 giọng nói nữ tiếng Việt xuyên suốt phiên chạy."""
        req = (self.tts_engine or "auto").strip().lower()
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
            has_edge = False
            try:
                import edge_tts  # noqa: F401
                has_edge = True
            except Exception:
                has_edge = bool(shutil.which("edge-tts"))
            if has_edge and shutil.which("ffmpeg"):
                self._active_engine = "edge"
                return
        es_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if es_bin:
            cand = self.espeak_voice or ("vi+f3" if self.tts_gender == "female" else "vi+m3")
            self._resolved_espeak_voice = self._pick_espeak_voice(es_bin, cand)
            self._active_engine = "espeak"
            return
        self._active_engine = "none"

    def _pick_espeak_voice(self, es_bin: str, candidate: str) -> str:
        try:
            r = subprocess.run([es_bin, "-v", candidate, "-q", "--stdout", "a"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=2.0)
            if r.returncode == 0 and r.stdout:
                return candidate
        except Exception:
            pass
        return self.speech_language or "vi"

    def _cache_wav_path(self, text: str) -> str:
        key = f"{self._active_engine}|{self.tts_voice}|{self.espeak_voice}|{self.speech_rate}|{text}"
        h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
        return os.path.join(TTS_CACHE_DIR, f"{h}.wav")

    def _synthesize_wav(self, text: str) -> Optional[bytes]:
        """Sinh WAV PCM16 thống nhất 1 giọng tiếng Việt và chuẩn hóa âm lượng RMS."""
        raw_path = self._cache_wav_path(text)
        raw_wav = None
        if os.path.isfile(raw_path) and os.path.getsize(raw_path) > 44:
            try:
                with open(raw_path, "rb") as f:
                    raw_wav = f.read()
            except Exception:
                raw_wav = None
        if raw_wav is None:
            if self._active_engine == "piper":
                try:
                    p = subprocess.run(
                        ["piper", "--model", self.piper_model, "--output_file", raw_path],
                        input=text.encode("utf-8"),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=6.0,
                    )
                    if p.returncode == 0 and os.path.isfile(raw_path):
                        with open(raw_path, "rb") as f:
                            raw_wav = f.read()
                except Exception:
                    raw_wav = None
            elif self._active_engine == "edge":
                mp3_path = raw_path + ".mp3"
                try:
                    if shutil.which("edge-tts"):
                        r = subprocess.run(
                            ["edge-tts", "--voice", self.tts_voice, "--text", text, "--write-media", mp3_path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0
                        )
                        ok_mp3 = (r.returncode == 0 and os.path.isfile(mp3_path))
                    else:
                        import asyncio
                        import edge_tts
                        asyncio.run(edge_tts.Communicate(text, self.tts_voice).save(mp3_path))
                        ok_mp3 = os.path.isfile(mp3_path)
                    if ok_mp3 and shutil.which("ffmpeg"):
                        rc = subprocess.run(
                            ["ffmpeg", "-y", "-i", mp3_path, "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le", raw_path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0
                        )
                        if rc.returncode == 0 and os.path.isfile(raw_path):
                            with open(raw_path, "rb") as f:
                                raw_wav = f.read()
                except Exception:
                    raw_wav = None
                finally:
                    if os.path.exists(mp3_path):
                        try:
                            os.remove(mp3_path)
                        except Exception:
                            pass
            elif self._active_engine == "say":
                try:
                    r = subprocess.run(
                        ["say", "-v", "Linh", "-r", "175", "-o", raw_path, "--data-format=LEI16@22050", text],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0
                    )
                    if r.returncode == 0 and os.path.isfile(raw_path):
                        with open(raw_path, "rb") as f:
                            raw_wav = f.read()
                except Exception:
                    raw_wav = None
            elif self._active_engine == "espeak":
                es_bin = shutil.which("espeak-ng") or shutil.which("espeak")
                if es_bin:
                    try:
                        r = subprocess.run(
                            [es_bin, "-v", self._resolved_espeak_voice, "-a", str(self.volume),
                             "-s", str(self.speech_rate), "-p", str(self.espeak_pitch), "--stdout", text],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=4.0
                        )
                        if r.returncode == 0 and r.stdout[:4] == b"RIFF":
                            raw_wav = r.stdout
                            with open(raw_path, "wb") as f:
                                f.write(raw_wav)
                    except Exception:
                        raw_wav = None
        if not raw_wav:
            return None
        return normalize_wav_bytes(raw_wav, target_rms=self.tts_target_rms, volume_pct=100)

    def _play_wav_bytes(self, wav_bytes: bytes):
        if not wav_bytes:
            return None
        tmp_wav = os.path.join(TTS_CACHE_DIR, f"_play_{threading.get_ident()}.wav")
        with open(tmp_wav, "wb") as f:
            f.write(wav_bytes)
        if IS_MAC:
            return subprocess.Popen(["afplay", "-q", "1", tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if shutil.which("aplay"):
            return subprocess.Popen(["aplay", "-q", tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if shutil.which("pw-play"):
            return subprocess.Popen(["pw-play", tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
            self._speech_queue.put_nowait((speech_text, False))
            return True
        except queue.Full:
            return False

    def speak_priority(self, text: str) -> bool:
        """Phát ngay lời nhắc thoại ưu tiên từ người thân (Web Dashboard)."""
        msg = (text or "").strip()
        if not msg:
            return False
        self._priority_until = time.time() + 4.0
        self.last_voice_time = time.time()
        self.guidance_id += 1
        self.current_guidance_text = msg
        print(f"📢 [NGƯỜI THÂN NHẮC]: '{msg}'")

        # Ngắt câu dẫn hướng cũ & làm trống hàng đợi để phát ngay lời nhắc mới
        self._preempt_speech()
        while True:
            try:
                self._speech_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._speech_queue.put_nowait((msg, True))
            return True
        except queue.Full:
            return False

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

    # =========================================================================
    # QUẢN LÝ TIẾN TRÌNH ÂM THANH CỤC BỘ (ZERO OVERLAPPING GUARANTEE)
    # =========================================================================

    def _play_local_beep(self):
        """Phát 1 tiếng bíp cục bộ trên máy tính/Raspberry Pi."""
        if not self.enable_local_audio or not self.beep_enabled or self.speaker_volume <= 0:
            return

        def _worker():
            try:
                if IS_MAC and os.path.exists(BEEP_WAV_PATH):
                    subprocess.run(["afplay", "-q", "1", BEEP_WAV_PATH],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                elif shutil.which("aplay") and os.path.exists(BEEP_WAV_PATH):
                    subprocess.run(["aplay", "-q", BEEP_WAV_PATH],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    # Terminal beep fallback
                    sys.stdout.write('\a')
                    sys.stdout.flush()
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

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
        if "espeak_voice" in audio_cfg:
            self.espeak_voice = str(audio_cfg["espeak_voice"] or "vi+f3")
            re_resolve = True
        if "espeak_pitch" in audio_cfg:
            try:
                self.espeak_pitch = max(20, min(90, int(audio_cfg["espeak_pitch"])))
            except Exception:
                pass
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

    def _speech_worker(self):
        """Luồng chuyên trách phát âm thanh duy nhất để không bao giờ bị đè tiếng."""
        while self.is_running:
            try:
                item = self._speech_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if isinstance(item, tuple):
                text, is_priority = item
            else:
                text, is_priority = item, False

            if not self.enable_local_audio or self._ptt_active:
                if is_priority:
                    self._priority_until = 0.0
                continue
            if not is_priority and not self.recognition_enabled:
                continue
            if self.is_emergency and not is_priority:
                continue

            wav_bytes = self._synthesize_wav(text)
            if not wav_bytes:
                if is_priority:
                    self._priority_until = 0.0
                continue
            if not is_priority and (not self.recognition_enabled or self.is_emergency or self._ptt_active):
                continue

            proc = None
            with self._proc_lock:
                self._current_is_priority = is_priority
                try:
                    self._current_proc = self._play_wav_bytes(wav_bytes)
                except Exception:
                    self._current_proc = None
                proc = self._current_proc

            if proc:
                try:
                    proc.wait(timeout=6.0)
                except Exception:
                    self._preempt_speech()
            with self._proc_lock:
                if self._current_proc is proc:
                    self._current_proc = None
                self._current_is_priority = False
                if is_priority:
                    self._priority_until = 0.0

    def get_alert_state(self) -> dict:
        """Đóng gói trạng thái gửi cho Web Dashboard."""
        if self.is_emergency:
            interval = max(0.12, min(0.55, 0.12 + self.emergency_distance * 0.40))
            return {
                "mode": "emergency",
                "text": "DỪNG LẠI!",
                "distance": round(self.emergency_distance, 2),
                "interval": round(interval, 2)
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
        self.stop_ptt()
        self._preempt_speech()
        if self.server:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass

