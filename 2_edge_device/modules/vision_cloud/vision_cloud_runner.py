"""
vision_cloud_runner.py - Client VLM gọi Ollama GPU server (qwen2.5vl:3b)
=======================================================================
- Gọi trực tiếp endpoint local/LAN/Tailscale của Ollama (mặc định http://127.0.0.1:11434).
  Trên Raspberry Pi 4 đặt BLINDNAV_VLM_URL=http://<GPU_IP>:11434 (LAN/Tailscale).
- Không cần gói `openai` (dùng `requests` HTTP nhẹ, hỗ trợ keep_alive=30m chống cold start).
- Resize ảnh gọn 384–448px (mặc định 416px) để giảm token ảnh và trả lời cực nhanh.
- Single-flight lock: chặn xếp chồng nhiều request VLM cùng lúc.
- Prompt cực ngắn 1–2 câu tiếng Việt dẫn đường cho người khiếm thị.
"""

from __future__ import annotations

import base64
import logging
import os
import threading
import time
from typing import Any, Dict, Optional

import cv2
import requests

logger = logging.getLogger("blindnav.vlm")

DEFAULT_VLM_URL = os.getenv("BLINDNAV_VLM_URL", os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
DEFAULT_VLM_MODEL = os.getenv("BLINDNAV_VLM_MODEL", "qwen2.5vl:3b")
DEFAULT_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

SYSTEM_PROMPT = (
    "Quan sát ảnh và mô tả ngắn gọn, tự nhiên bằng 1 đến 2 câu tiếng Việt dễ hiểu. "
    "Nêu những gì thực sự thấy rõ trước mặt (như người, xe, bàn ghế, cửa, tường, cây) và vị trí bên trái, ở giữa hay bên phải. "
    "Chỉ nói điều chắc chắn thấy trong ảnh, không suy đoán hướng đi hay thêm lời chào. "
    "Ví dụ: Trước mặt có hai người đứng gần cửa, bên phải có một chiếc xe máy."
)


def _trim_vlm_text(raw_text: str, max_sentences: int = 2, max_chars: int = 160) -> str:
    """Hard-limit VLM speech to 1-2 short natural sentences so TTS stays fast & uncluttered."""
    cleaned = " ".join(ln.strip(" -*•\t") for ln in (raw_text or "").splitlines() if ln.strip()).strip()
    if not cleaned:
        return ""
    # Split on sentence-ending punctuation while keeping delimiters
    import re
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    kept = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        kept.append(p)
        if len(kept) >= max_sentences:
            break
    out = " ".join(kept)
    if len(out) > max_chars:
        cut = out[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        out = (cut + ".") if cut else out[:max_chars]
    return out

_SINGLE_FLIGHT_LOCK = threading.Lock()


def _normalize_ollama_chat_url(base_url: str) -> str:
    url = (base_url or DEFAULT_VLM_URL).strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    if url.endswith("/api/chat"):
        return url
    return f"{url}/api/chat"


def process_and_encode_image(frame, max_size: int = 416, jpeg_quality: int = 70) -> str:
    """Resize ảnh về vùng 384–448px (mặc định 416px) và nén JPEG base64."""
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("Khung hình trống")
    target = max(384, min(448, int(max_size)))
    h, w = frame.shape[:2]
    if max(h, w) > target:
        scale = target / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Không mã hóa được ảnh JPEG")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def is_vlm_busy() -> bool:
    locked = _SINGLE_FLIGHT_LOCK.locked()
    return locked


def describe_scene(
    frame,
    *,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    max_size: int = 448,
    timeout_s: float = 60.0,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    cancel_event: Optional[threading.Event] = None,
    prompt: str = SYSTEM_PROMPT,
) -> Dict[str, Any]:
    """
    Gọi VLM Ollama bất đồng bộ với single-flight lock.
    Trả về dict: {ok, text, latency_s, model, endpoint, error, busy, cancelled}.
    """
    endpoint = _normalize_ollama_chat_url(base_url or DEFAULT_VLM_URL)
    mdl = (model or DEFAULT_VLM_MODEL).strip() or DEFAULT_VLM_MODEL

    if cancel_event is not None and cancel_event.is_set():
        return {
            "ok": False, "text": "", "latency_s": 0.0,
            "model": mdl, "endpoint": endpoint,
            "error": "Đã hủy VLM", "busy": False, "cancelled": True,
        }

    acquired = _SINGLE_FLIGHT_LOCK.acquire(blocking=False)
    if not acquired:
        return {
            "ok": False, "text": "", "latency_s": 0.0,
            "model": mdl, "endpoint": endpoint,
            "error": "VLM đang xử lý ảnh trước đó", "busy": True, "cancelled": False,
        }

    t0 = time.perf_counter()
    try:
        b64 = process_and_encode_image(frame, max_size=max_size)
        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
                "model": mdl, "endpoint": endpoint,
                "error": "Đã hủy VLM", "busy": False, "cancelled": True,
            }

        payload = {
            "model": mdl,
            "stream": False,
            "keep_alive": keep_alive,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [b64],
                }
            ],
            "options": {
                "temperature": 0.15,
                "num_predict": 80,
            },
        }
        resp = requests.post(endpoint, json=payload, timeout=(2.5, float(timeout_s)))
        resp.raise_for_status()
        data = resp.json()
        raw_text = str((data.get("message") or {}).get("content") or "").strip()
        text = _trim_vlm_text(raw_text, max_sentences=2, max_chars=160)
        latency = round(time.perf_counter() - t0, 2)

        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": False, "text": "", "latency_s": latency,
                "model": mdl, "endpoint": endpoint,
                "error": "Đã hủy VLM", "busy": False, "cancelled": True,
            }

        if not text:
            return {
                "ok": False, "text": "", "latency_s": latency,
                "model": mdl, "endpoint": endpoint,
                "error": "VLM trả về nội dung rỗng", "busy": False, "cancelled": False,
            }

        logger.info("[VLM] %.2fs | %s | %s", latency, mdl, text)
        return {
            "ok": True, "text": text, "latency_s": latency,
            "model": mdl, "endpoint": endpoint,
            "error": "", "busy": False, "cancelled": False,
        }
    except requests.exceptions.Timeout:
        return {
            "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
            "model": mdl, "endpoint": endpoint,
            "error": "Quá thời gian kết nối server VLM", "busy": False, "cancelled": False,
        }
    except requests.exceptions.RequestException as exc:
        return {
            "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
            "model": mdl, "endpoint": endpoint,
            "error": f"Không kết nối được server VLM ({exc.__class__.__name__})", "busy": False, "cancelled": False,
        }
    except Exception as exc:
        return {
            "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
            "model": mdl, "endpoint": endpoint,
            "error": str(exc), "busy": False, "cancelled": False,
        }
    finally:
        _SINGLE_FLIGHT_LOCK.release()


def call_qwen_vl_server(frame, *, base_url: Optional[str] = None, model: Optional[str] = None) -> str:
    """Wrapper tương thích ngược trả về chuỗi mô tả ngắn gọn hoặc thông báo lỗi."""
    res = describe_scene(frame, base_url=base_url, model=model)
    if res["ok"]:
        return res["text"]
    return f"Lỗi gọi VLM: {res['error']}"
