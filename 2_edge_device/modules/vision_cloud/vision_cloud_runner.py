"""
vision_cloud_runner.py - Client VLM hỗ trợ OpenRouter (free vision) & Ollama GPU server
======================================================================================
- Hỗ trợ 2 provider:
  1. `openrouter`: gọi trực tiếp https://openrouter.ai/api/v1/chat/completions
     (OpenAI-compatible, mặc định `google/gemma-4-26b-a4b-it:free` hoặc `openrouter/free`).
     Đọc API key từ tham số `api_key` hoặc biến môi trường `OPENROUTER_API_KEY`.
  2. `ollama`: gọi trực tiếp endpoint local/LAN/Tailscale của Ollama (mặc định http://127.0.0.1:11434).
- Không cần gói `openai` (chỉ dùng `requests` HTTP nhẹ).
- Resize ảnh gọn 384–448px (mặc định 416px) để giảm token ảnh và trả lời nhanh.
- Single-flight lock: chặn xếp chồng nhiều request VLM cùng lúc.
- Prompt cực ngắn 1–2 câu tiếng Việt dẫn đường cho người khiếm thị.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import threading
import time
from typing import Any

import cv2
import requests

logger = logging.getLogger("blindnav.vlm")

DEFAULT_VLM_PROVIDER = os.getenv("BLINDNAV_VLM_PROVIDER", "openrouter").strip().lower()
DEFAULT_VLM_URL = os.getenv("BLINDNAV_VLM_URL", os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
DEFAULT_OPENROUTER_URL = os.getenv(
    "BLINDNAV_OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions"
).rstrip("/")
DEFAULT_OPENROUTER_MODEL = os.getenv("BLINDNAV_OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it:free")
DEFAULT_VLM_MODEL = os.getenv(
    "BLINDNAV_VLM_MODEL",
    DEFAULT_OPENROUTER_MODEL if DEFAULT_VLM_PROVIDER == "openrouter" else "qwen2.5vl:3b",
)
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


def _normalize_openrouter_url(base_url: str | None) -> str:
    url = (base_url or DEFAULT_OPENROUTER_URL).strip().rstrip("/")
    if not url or "127.0.0.1:11434" in url or "localhost:11434" in url:
        return DEFAULT_OPENROUTER_URL
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/api/v1") or url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/api/v1/chat/completions"


def _resolve_provider(provider: str | None, base_url: str | None, model: str | None) -> str:
    prov = (provider or DEFAULT_VLM_PROVIDER or "").strip().lower()
    if prov in ("openrouter", "ollama"):
        return prov
    url_low = (base_url or "").lower()
    mdl_low = (model or "").lower()
    if "openrouter.ai" in url_low or mdl_low.endswith(":free") or mdl_low == "openrouter/free":
        return "openrouter"
    return "ollama"


def process_and_encode_image(frame, max_size: int = 416, jpeg_quality: int = 70) -> str:
    """Resize ảnh về vùng 384–448px (mặc định 416px) và nén JPEG base64."""
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("Khung hình trống")
    target = max(384, min(448, int(max_size)))
    h, w = frame.shape[:2]
    if max(h, w) > target:
        scale = target / float(max(h, w))
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Không mã hóa được ảnh JPEG")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def is_vlm_busy() -> bool:
    return _SINGLE_FLIGHT_LOCK.locked()


def _extract_openai_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content", "")
    if isinstance(content, list):
        parts = [str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("text")]
        return " ".join(parts).strip()
    return str(content or "").strip()


def _post_openrouter(
    endpoint: str,
    mdl: str,
    b64: str,
    prompt: str,
    api_key: str,
    timeout_s: float,
) -> str:
    if not api_key:
        raise ValueError("Thiếu biến môi trường OPENROUTER_API_KEY")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://blindnav.local",
        "X-Title": "BlindNav-PBL6",
    }
    payload = {
        "model": mdl,
        "temperature": 0.15,
        "max_tokens": 120,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=(10.0, float(timeout_s)))
    if resp.status_code == 429:
        raise RuntimeError("Quá giới hạn lượt miễn phí OpenRouter (429), vui lòng thử lại sau")
    if resp.status_code in (401, 403):
        raise RuntimeError(f"API key OpenRouter không hợp lệ ({resp.status_code})")
    resp.raise_for_status()
    return _extract_openai_content(resp.json())


def _post_ollama(
    endpoint: str,
    mdl: str,
    b64: str,
    prompt: str,
    keep_alive: str,
    timeout_s: float,
) -> str:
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
    return str((data.get("message") or {}).get("content") or "").strip()


def describe_scene(
    frame,
    *,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_size: int = 448,
    timeout_s: float = 12.0,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    cancel_event: threading.Event | None = None,
    prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """
    Gọi VLM (OpenRouter hoặc Ollama) bất đồng bộ với single-flight lock.
    Trả về dict: {ok, text, latency_s, model, provider, endpoint, error, busy, cancelled}.
    """
    active_provider = _resolve_provider(provider, base_url, model)
    if active_provider == "openrouter":
        endpoint = _normalize_openrouter_url(base_url)
        mdl = (model or DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL
        resolved_key = (api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")).strip()
    else:
        endpoint = _normalize_ollama_chat_url(base_url or DEFAULT_VLM_URL)
        mdl = (model or DEFAULT_VLM_MODEL).strip() or DEFAULT_VLM_MODEL
        resolved_key = ""

    if cancel_event is not None and cancel_event.is_set():
        return {
            "ok": False, "text": "", "latency_s": 0.0,
            "model": mdl, "provider": active_provider, "endpoint": endpoint,
            "error": "Đã hủy VLM", "busy": False, "cancelled": True,
        }

    acquired = _SINGLE_FLIGHT_LOCK.acquire(blocking=False)
    if not acquired:
        return {
            "ok": False, "text": "", "latency_s": 0.0,
            "model": mdl, "provider": active_provider, "endpoint": endpoint,
            "error": "VLM đang xử lý ảnh trước đó", "busy": True, "cancelled": False,
        }

    t0 = time.perf_counter()
    try:
        b64 = process_and_encode_image(frame, max_size=max_size)
        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
                "model": mdl, "provider": active_provider, "endpoint": endpoint,
                "error": "Đã hủy VLM", "busy": False, "cancelled": True,
            }

        if active_provider == "openrouter":
            raw_text = _post_openrouter(endpoint, mdl, b64, prompt, resolved_key, timeout_s)
        else:
            raw_text = _post_ollama(endpoint, mdl, b64, prompt, keep_alive, timeout_s)

        text = _trim_vlm_text(raw_text, max_sentences=2, max_chars=160)
        latency = round(time.perf_counter() - t0, 2)

        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": False, "text": "", "latency_s": latency,
                "model": mdl, "provider": active_provider, "endpoint": endpoint,
                "error": "Đã hủy VLM", "busy": False, "cancelled": True,
            }

        if not text:
            return {
                "ok": False, "text": "", "latency_s": latency,
                "model": mdl, "provider": active_provider, "endpoint": endpoint,
                "error": "VLM trả về nội dung rỗng", "busy": False, "cancelled": False,
            }

        logger.info("[VLM:%s] %.2fs | %s | %s", active_provider, latency, mdl, text)
        return {
            "ok": True, "text": text, "latency_s": latency,
            "model": mdl, "provider": active_provider, "endpoint": endpoint,
            "error": "", "busy": False, "cancelled": False,
        }
    except requests.exceptions.Timeout:
        return {
            "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
            "model": mdl, "provider": active_provider, "endpoint": endpoint,
            "error": "Quá thời gian kết nối server VLM", "busy": False, "cancelled": False,
        }
    except requests.exceptions.RequestException as exc:
        return {
            "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
            "model": mdl, "provider": active_provider, "endpoint": endpoint,
            "error": f"Không kết nối được server VLM ({exc.__class__.__name__})", "busy": False, "cancelled": False,
        }
    except Exception as exc:
        return {
            "ok": False, "text": "", "latency_s": round(time.perf_counter() - t0, 2),
            "model": mdl, "provider": active_provider, "endpoint": endpoint,
            "error": str(exc), "busy": False, "cancelled": False,
        }
    finally:
        _SINGLE_FLIGHT_LOCK.release()


def call_qwen_vl_server(
    frame,
    *,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> str:
    """Wrapper tương thích ngược trả về chuỗi mô tả ngắn gọn hoặc thông báo lỗi."""
    res = describe_scene(frame, provider=provider, base_url=base_url, model=model)
    if res["ok"]:
        return res["text"]
    return f"Lỗi gọi VLM: {res['error']}"
