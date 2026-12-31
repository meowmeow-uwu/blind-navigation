"""
app.py - FastAPI Backend cho BlindNav Care Dashboard (chạy trên Raspberry Pi 4 & PC)
====================================================================================
Chạy bằng:
    uvicorn backend.app:app --host 0.0.0.0 --port 8080
(từ thư mục `3_web_dashboard/`).
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import signal
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import (
    AuthManager,
    SESSION_COOKIE_NAME,
    SESSION_TTL_S,
    USER_WRITE_SETTINGS_KEYS,
    filter_settings_for_role,
    filter_telemetry_for_user,
)
from .config import FRONTEND_DIR, MODEL_DEV_DIR
from .engine import EdgePipelineEngine
from .exceptions import EdgeAppError
from .training import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_IMAGES,
    MAX_WEBHOOK_PAYLOAD_BYTES,
    SUPPORTED_IMAGE_SUFFIXES,
    TrainingManager,
    parse_new_annotations,
    parse_text_prompts,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("blindnav.api")

auth_manager = AuthManager()
engine = EdgePipelineEngine()
training_manager = TrainingManager(engine.registry, lambda model_id: engine.select_model(model_id))


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class QuickLoginRequest(BaseModel):
    role: str = Field(..., pattern="^(admin|user)$")


# ------------------------------------------------------------------
# Pydantic Schemas
# ------------------------------------------------------------------
class SelectModelRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    conf_threshold: Optional[float] = Field(None, ge=0.05, le=0.95)
    nms_threshold: Optional[float] = Field(None, ge=0.10, le=0.95)


class TrainingReviewRequest(BaseModel):
    approved: bool


class TrainingCallbackRequest(BaseModel):
    stage: Optional[str] = None
    status: Optional[str] = None
    epoch: Optional[int] = Field(None, ge=0)
    epochs: Optional[int] = Field(None, ge=1)
    progress: Optional[int] = Field(None, ge=0, le=100)
    metrics: Optional[Dict[str, Any]] = None
    message: Optional[str] = Field(None, max_length=500)
    error: Optional[str] = Field(None, max_length=2000)


class SelectTrackerRequest(BaseModel):
    tracker_id: str = Field(..., min_length=1)
    max_age: Optional[int] = Field(None, ge=1, le=90)
    min_hits: Optional[int] = Field(None, ge=1, le=10)
    iou_threshold: Optional[float] = Field(None, ge=0.05, le=0.95)


class CameraSourceRequest(BaseModel):
    mode: str = Field(..., pattern="^(auto|camera|video|standby)$")
    device_id: Optional[int] = Field(None, ge=0, le=16)


class SimulateRequest(BaseModel):
    scenario: str = Field("normal")
    distance_m: Optional[float] = Field(None, ge=0.05, le=4.0)


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=300)


class DistanceModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(ultrasonic_only|camera_only|auto_fusion)$")


class SosSimulateRequest(BaseModel):
    action: str = Field("fall", pattern="^(fall)$")


class ImuSetZeroRequest(BaseModel):
    apply_to_ai: bool = False


class ImuCalibrateAxesRequest(BaseModel):
    step: int = Field(..., ge=1, le=2)
    duration_s: float = Field(1.5, ge=0.05, le=5.0)


class ImuCalibrateDirectionRequest(BaseModel):
    direction: str = Field(..., pattern="^(zero|front|back|right|left|apply|reset)$")
    height_m: Optional[float] = Field(None, ge=0.0, le=3.0)
    duration_s: float = Field(1.2, ge=0.05, le=5.0)


class ImuSetHeightRequest(BaseModel):
    height_m: float = Field(..., ge=0.0, le=3.0)


class ImuFlipVerticalRequest(BaseModel):
    flip_ai_axis: bool = False


class SosAckRequest(BaseModel):
    caregiver_name: str = Field("Người thân", max_length=60)


class CaregiverMessageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=240)
    sender: str = Field("Người thân", max_length=60)
    mode: str = Field("text", pattern="^(text|voice)$")


class VlmDescribeRequest(BaseModel):
    action: str = Field("describe", pattern="^(describe|toggle|start|stop)$")


class SettingsUpdateRequest(BaseModel):
    device_name: Optional[str] = None
    conf_threshold: Optional[float] = Field(None, ge=0.05, le=0.95)
    nms_threshold: Optional[float] = Field(None, ge=0.10, le=0.95)
    emergency_distance_m: Optional[float] = Field(None, ge=0.2, le=3.5)
    distance_mode: Optional[str] = Field(None, pattern="^(ultrasonic_only|camera_only|auto_fusion)$")
    ultrasonic_trig_pin: Optional[int] = Field(None, ge=2, le=27)
    ultrasonic_echo_pin: Optional[int] = Field(None, ge=2, le=27)
    gps_port: Optional[str] = None
    gps_baudrate: Optional[int] = Field(None, ge=1200, le=230400)
    tts_enabled: Optional[bool] = None
    tts_cooldown_s: Optional[float] = Field(None, ge=1.0, le=30.0)
    fall_sos_countdown_s: Optional[float] = Field(None, ge=2.0, le=60.0)
    fall_detect_mode: Optional[str] = Field(None, pattern="^(hybrid|ml|fsm)$")
    fall_ml_threshold: Optional[float] = Field(None, ge=0.10, le=0.95)
    fall_low_height_enabled: Optional[bool] = None
    fall_low_height_m: Optional[float] = Field(None, ge=0.15, le=1.50)
    vlm_provider: Optional[str] = Field(None, pattern="^(ollama|openrouter)$")
    vlm_url: Optional[str] = None
    vlm_model: Optional[str] = None
    vlm_button_pin: Optional[int] = Field(None, ge=2, le=27)
    speaker_volume: Optional[int] = Field(None, ge=0, le=100)


# ------------------------------------------------------------------
# Webhook Security & Streaming Upload Helpers
# ------------------------------------------------------------------
def _require_valid_job_token(job_id: str, x_job_token: Optional[str]) -> None:
    if not x_job_token:
        raise HTTPException(status_code=401, detail="Thiếu header xác thực X-Job-Token.")
    if not training_manager.verify_job_token(job_id, x_job_token):
        raise HTTPException(status_code=403, detail="X-Job-Token không hợp lệ hoặc đã hết hạn.")


async def _stream_upload_with_limit(
    upload: UploadFile,
    destination: Path,
    *,
    max_bytes: int,
    running_total: int = 0,
) -> int:
    """Stream an UploadFile to disk while enforcing strict cumulative byte limit."""
    written = 0
    with destination.open("wb") as handle:
        while chunk := await upload.read(1024 * 1024):
            written += len(chunk)
            if running_total + written > max_bytes:
                limit_mb = max_bytes // (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=f"Payload vượt quá giới hạn {limit_mb} MB cho phép qua Cloudflare Tunnel.",
                )
            handle.write(chunk)
    if written == 0:
        raise HTTPException(status_code=400, detail=f"File tải lên bị rỗng: {upload.filename or destination.name}")
    return written


# ------------------------------------------------------------------
# Lifespan & FastAPI App
# ------------------------------------------------------------------
_shutdown_event: Optional[asyncio.Event] = None


def _is_shutting_down() -> bool:
    return _shutdown_event is not None and _shutdown_event.is_set()


async def _sleep_or_shutdown(timeout_s: float) -> bool:
    ev = _shutdown_event
    if ev is None:
        await asyncio.sleep(timeout_s)
        return False
    if ev.is_set():
        return True
    try:
        await asyncio.wait_for(ev.wait(), timeout=timeout_s)
        return True
    except asyncio.TimeoutError:
        return ev.is_set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _shutdown_event
    loop = asyncio.get_running_loop()
    ev = asyncio.Event()
    _shutdown_event = ev
    prev_handlers: Dict[int, Any] = {}

    def _make_handler(prev: Any):
        def _handler(signum: int, frame: Any) -> None:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass
            if callable(prev):
                prev(signum, frame)
        return _handler

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is None:
            continue
        try:
            prev = signal.getsignal(sig)
            prev_handlers[sig] = prev
            signal.signal(sig, _make_handler(prev))
        except (ValueError, OSError):
            pass

    engine.start()
    app.state.engine = engine
    try:
        yield
    finally:
        ev.set()
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        engine.stop()


app = FastAPI(
    title="BlindNav Edge API",
    description="Backend FastAPI chạy trên Raspberry Pi 4: model YOLO, tracking, camera, HC-SR04, GPS (chống crash).",
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


# ------------------------------------------------------------------
# Global Exception Handlers (NEVER leak raw crashes)
# ------------------------------------------------------------------
@app.exception_handler(EdgeAppError)
async def edge_error_handler(_request: Request, exc: EdgeAppError):
    return JSONResponse(status_code=exc.http_status, content=exc.to_dict())


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "ok": False,
            "code": "VALIDATION_ERROR",
            "severity": "WARN",
            "error": "Dữ liệu gửi lên không hợp lệ.",
            "detail": str(exc.errors()),
        },
    )


@app.exception_handler(HTTPException)
async def http_error_handler(_request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "ok": False,
            "code": f"HTTP_{exc.status_code}",
            "severity": "WARN" if exc.status_code < 500 else "ERR",
            "error": str(exc.detail),
            "detail": "",
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(_request: Request, exc: Exception):
    engine.events.log("API", "ERR", f"Unhandled exception: {exc}", code="INTERNAL_ERROR")
    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "code": "INTERNAL_ERROR",
            "severity": "ERR",
            "error": "Đã xảy ra lỗi nội bộ nhưng hệ thống vẫn đang hoạt động.",
            "detail": str(exc),
        },
    )


# ------------------------------------------------------------------
# Core REST APIs
# ------------------------------------------------------------------
@app.get("/api/health")
async def health():
    warnings = engine.events.get_warnings()
    return {
        "ok": True,
        "status": "degraded" if warnings else "healthy",
        "warning_count": len(warnings),
        "timestamp": time.time(),
    }


@app.post("/api/auth/login")
async def auth_login(req: LoginRequest, response: Response):
    res = auth_manager.login(req.username, req.password)
    if res is None:
        raise HTTPException(status_code=401, detail="Sai tên đăng nhập hoặc mật khẩu.")
    token, profile = res
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL_S,
        path="/",
    )
    engine.events.log("AUTH", "INFO", f"Đăng nhập: {profile['username']} ({profile['role']})")
    return {"ok": True, "user": profile, "token": token}


@app.post("/api/auth/quick-login")
async def auth_quick_login(req: QuickLoginRequest, response: Response):
    if os.getenv("BLINDNAV_QUICK_LOGIN", "1").strip().lower() in ("0", "false", "no", "off"):
        raise HTTPException(status_code=403, detail="Đăng nhập nhanh đã bị tắt.")
    res = auth_manager.login_by_role(req.role)
    if res is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản tương ứng.")
    token, profile = res
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL_S,
        path="/",
    )
    engine.events.log("AUTH", "INFO", f"Đăng nhập nhanh: {profile['username']} ({profile['role']})")
    return {"ok": True, "user": profile, "token": token}


@app.post("/api/auth/logout")
async def auth_logout(request: Request, response: Response):
    token = auth_manager.extract_token_from_request(request)
    auth_manager.logout(token)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
async def auth_me(request: Request):
    user = auth_manager.require_user(request)
    return {"ok": True, "user": user}


@app.get("/api/status")
async def status(request: Request):
    user = auth_manager.require_user(request)
    data = engine.get_telemetry()
    if user["role"] != "admin":
        data = filter_telemetry_for_user(data)
    return {"ok": True, "data": data}


@app.get("/api/models")
async def list_models(request: Request):
    auth_manager.require_admin(request)
    await asyncio.to_thread(engine.registry.refresh)
    active = engine.get_active_model_info()
    items = engine.registry.list_models()
    for it in items:
        it["active"] = (it["id"] == active["id"])
    return {"ok": True, "active_model_id": active["id"], "active": active, "models": items}


@app.post("/api/models/select")
async def select_model(req: SelectModelRequest, request: Request):
    auth_manager.require_admin(request)
    info = await asyncio.to_thread(
        engine.select_model,
        req.model_id,
        conf_threshold=req.conf_threshold,
        nms_threshold=req.nms_threshold,
    )
    return {"ok": True, "active": info, "message": f"Đã chuyển sang model: {info['name']}"}


@app.get("/api/training/models")
async def training_models(request: Request):
    auth_manager.require_admin(request)
    models = await asyncio.to_thread(training_manager.list_models)
    return {
        "ok": True,
        "backend": training_manager.get_backend_mode(),
        "training_available": training_manager.is_available(),
        "models": models,
    }


@app.post("/api/training/jobs", status_code=202)
async def create_training_job(
    request: Request,
    images: List[UploadFile] = File(...),
    model_id: str = Form(..., min_length=1),
    epochs: int = Form(50, ge=1, le=300),
    imgsz: int = Form(320),
    new_classes: str = Form("[]"),
    annotations: str = Form("[]"),
    text_prompts: str = Form("[]"),
):
    auth_manager.require_admin(request)
    backend_mode = training_manager.get_backend_mode()
    if not training_manager.is_available():
        detail = (
            "Chưa cấu hình Kaggle API (~/.kaggle/kaggle.json, BLINDNAV_KAGGLE_USERNAME, BLINDNAV_PUBLIC_URL)."
            if backend_mode == "kaggle"
            else "Máy chủ chưa cài Ultralytics/PyTorch nên chưa thể fine-tuning."
        )
        raise HTTPException(status_code=503, detail=detail)
    if imgsz not in {320, 640}:
        raise HTTPException(status_code=422, detail="imgsz chỉ hỗ trợ 320 hoặc 640.")
    if not images:
        raise HTTPException(status_code=422, detail="Tải lên ít nhất một ảnh.")
    if len(images) > MAX_UPLOAD_IMAGES:
        raise HTTPException(status_code=413, detail=f"Mỗi lần tải tối đa {MAX_UPLOAD_IMAGES} ảnh.")

    model_info = await asyncio.to_thread(training_manager.get_model_for_training, model_id)
    if model_info is None:
        raise HTTPException(status_code=400, detail="Chọn một model hợp lệ để fine-tuning.")
    if not model_info.get("available"):
        raise HTTPException(status_code=503, detail=f"Model {model_info['name']} không sẵn sàng trên máy chủ.")
    base_classes = list(model_info.get("classes") or [])
    if not base_classes:
        raise HTTPException(status_code=503, detail=f"Model {model_info['name']} thiếu thông tin class để tự gán nhãn.")

    try:
        added_names, manual_boxes = parse_new_annotations(
            new_classes, annotations, base_classes, len(images), allow_unlabeled=True
        )
        prompts = parse_text_prompts(text_prompts, added_names)
        if manual_boxes:
            prompts = []
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    upload_dir = MODEL_DEV_DIR / "datasets" / "dashboard_uploads" / "incoming" / uuid.uuid4().hex
    upload_dir.mkdir(parents=True, exist_ok=True)
    image_paths: List[Path] = []
    total_size = 0
    submitted = False
    try:
        for index, image in enumerate(images):
            suffix = Path(image.filename or "").suffix.lower()
            if suffix not in SUPPORTED_IMAGE_SUFFIXES:
                raise HTTPException(status_code=415, detail="Chỉ nhận ảnh JPG, PNG, BMP hoặc WebP.")
            image_path = upload_dir / f"image_{index:04d}{suffix}"
            image_size = 0
            with image_path.open("wb") as target:
                while chunk := await image.read(1024 * 1024):
                    image_size += len(chunk)
                    total_size += len(chunk)
                    if total_size > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Tổng dung lượng ảnh vượt quá 2 GiB.")
                    target.write(chunk)
            if image_size == 0:
                raise HTTPException(status_code=400, detail=f"Ảnh {image.filename or index + 1} bị rỗng.")
            image_paths.append(image_path)

        model_path = Path(model_info.get("path") or model_info["weights_file"])
        try:
            job = training_manager.start(
                image_paths=image_paths,
                model_id=str(model_info["id"]),
                model_path=model_path,
                model_name=str(model_info["name"]),
                model_family=str(model_info["family"]),
                class_names=base_classes + added_names,
                existing_count=len(base_classes),
                manual_boxes=manual_boxes,
                text_prompts=prompts,
                epochs=epochs,
                imgsz=imgsz,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        submitted = True
        return {"ok": True, "job": job}
    finally:
        for image in images:
            await image.close()
        if not submitted:
            shutil.rmtree(upload_dir, ignore_errors=True)


@app.get("/api/training/jobs")
async def list_training_jobs(request: Request):
    auth_manager.require_admin(request)
    return {"ok": True, "jobs": training_manager.list_jobs()}


@app.get("/api/training/jobs/{job_id}")
async def get_training_job(job_id: str, request: Request):
    auth_manager.require_admin(request)
    job = training_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ fine-tuning.")
    return {"ok": True, "job": job}


@app.get("/api/training/jobs/{job_id}/preview/{index}")
async def training_preview(job_id: str, index: int, request: Request):
    auth_manager.require_admin(request)
    image = await asyncio.to_thread(training_manager.preview, job_id, index)
    if image is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh xem nhãn.")
    return Response(content=image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/training/jobs/{job_id}/review")
async def review_training(job_id: str, req: TrainingReviewRequest, request: Request):
    auth_manager.require_admin(request)
    if not training_manager.review(job_id, req.approved):
        raise HTTPException(status_code=409, detail="Tác vụ không chờ xác nhận nhãn.")
    return {"ok": True}


# ------------------------------------------------------------------
# Kaggle Remote Worker Webhook Endpoints (Cloudflare Tunnel)
# ------------------------------------------------------------------
@app.post("/api/training/jobs/{job_id}/callback")
async def training_kaggle_callback(
    job_id: str,
    req: TrainingCallbackRequest,
    x_job_token: Optional[str] = Header(None, alias="X-Job-Token"),
):
    _require_valid_job_token(job_id, x_job_token)
    try:
        job = training_manager.handle_callback(job_id, req.model_dump(exclude_none=True))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "job": job}


@app.post("/api/training/jobs/{job_id}/autolabel_result")
async def training_kaggle_autolabel_result(
    job_id: str,
    labels_zip: UploadFile = File(...),
    previews_zip: UploadFile = File(...),
    summary_json: str = Form("{}"),
    x_job_token: Optional[str] = Header(None, alias="X-Job-Token"),
):
    _require_valid_job_token(job_id, x_job_token)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"blindnav_autolabel_{job_id}_"))
    try:
        labels_path = tmp_dir / "labels_bundle.zip"
        previews_path = tmp_dir / "previews_bundle.zip"
        total_written = await _stream_upload_with_limit(
            labels_zip,
            labels_path,
            max_bytes=MAX_WEBHOOK_PAYLOAD_BYTES,
            running_total=0,
        )
        await _stream_upload_with_limit(
            previews_zip,
            previews_path,
            max_bytes=MAX_WEBHOOK_PAYLOAD_BYTES,
            running_total=total_written,
        )
        try:
            job = await asyncio.to_thread(
                training_manager.handle_autolabel_result,
                job_id,
                labels_path,
                previews_path,
                summary_json,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "job": job}
    finally:
        await labels_zip.close()
        await previews_zip.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/training/jobs/{job_id}/artifact")
async def training_kaggle_artifact(
    job_id: str,
    artifact_file: UploadFile = File(...),
    metadata_json: str = Form(...),
    x_job_token: Optional[str] = Header(None, alias="X-Job-Token"),
):
    _require_valid_job_token(job_id, x_job_token)
    raw_name = Path(artifact_file.filename or "artifact.onnx").name
    suffix = Path(raw_name).suffix.lower()
    if suffix not in {".onnx", ".zip"}:
        await artifact_file.close()
        raise HTTPException(status_code=415, detail="Artifact chỉ chấp nhận định dạng .onnx hoặc .zip (NCNN).")

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"blindnav_artifact_{job_id}_"))
    try:
        artifact_path = tmp_dir / raw_name
        await _stream_upload_with_limit(
            artifact_file,
            artifact_path,
            max_bytes=MAX_WEBHOOK_PAYLOAD_BYTES,
            running_total=0,
        )
        try:
            job = await asyncio.to_thread(
                training_manager.handle_artifact,
                job_id,
                artifact_path,
                raw_name,
                metadata_json,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "job": job}
    finally:
        await artifact_file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/trackers")
async def list_trackers(request: Request):
    auth_manager.require_admin(request)
    active = engine.tracker.get_active_info()
    return {"ok": True, "active_tracker_id": active["id"], "active": active, "trackers": engine.tracker.get_catalog()}


@app.post("/api/trackers/select")
async def select_tracker(req: SelectTrackerRequest, request: Request):
    auth_manager.require_admin(request)
    info = engine.select_tracker(
        req.tracker_id,
        max_age=req.max_age,
        min_hits=req.min_hits,
        iou_threshold=req.iou_threshold,
    )
    return {"ok": True, "active": info, "message": f"Đã chuyển sang tracker: {info['name']}"}


@app.get("/api/hardware")
async def hardware_status(request: Request):
    auth_manager.require_admin(request)
    return {
        "ok": True,
        "camera": engine.camera.get_status(),
        "ultrasonic": engine.ultrasonic.get_status(),
        "gps": engine.gps.get_status(),
        "mpu6050": (
            engine._mpu.get_status()
            if engine._mpu is not None
            else {"name": "IMU MPU-6050 (GY-521)", "status": "error", "available": False, "simulated": False, "message": "Chưa có driver MPU-6050."}
        ),
        "vlm_button": engine.vlm_button.get_status(),
        "system": engine.sys_mon.get_metrics(),
        "warnings": engine.events.get_warnings(),
    }


@app.get("/api/sos/status")
async def sos_status(request: Request):
    user = auth_manager.require_user(request)
    info = engine.get_sos_status()
    if user["role"] != "admin":
        info = {
            "state": info.get("state", "NORMAL"),
            "is_countdown": bool(info.get("is_countdown", False)),
            "sos_active": bool(info.get("sos_active", False)),
            "countdown_remaining_s": info.get("countdown_remaining_s", 0.0),
            "countdown_total_s": info.get("countdown_total_s", 10.0),
            "sos_event": info.get("sos_event"),
            "acked": bool(info.get("acked", False)),
            "acked_by": info.get("acked_by", ""),
            "acked_ts": info.get("acked_ts", 0.0),
            "silenced": bool(info.get("silenced", False)),
            "silence_seq": int(info.get("silence_seq", 0)),
            "has_snapshot": bool(info.get("has_snapshot", False)),
        }
    return {"ok": True, **info}


@app.get("/api/trips")
async def list_trips(request: Request, limit: int = Query(50, ge=1, le=200)):
    auth_manager.require_user(request)
    _ = limit
    return {"ok": True, "trips": []}


@app.get("/api/falls/history")
async def falls_history(request: Request, limit: int = Query(50, ge=1, le=200)):
    auth_manager.require_user(request)
    import json
    from .engine import SOS_EVENTS_DIR
    hist_file = SOS_EVENTS_DIR / "fall_history.jsonl"
    events: List[Dict[str, Any]] = []
    if hist_file.exists():
        try:
            lines = hist_file.read_text(encoding="utf-8").splitlines()
            for line in reversed(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        raw_lat = item.get("lat")
                        raw_lng = item.get("lng") if item.get("lng") is not None else item.get("lon")
                        try:
                            lat_v = float(raw_lat) if raw_lat is not None else None
                            lng_v = float(raw_lng) if raw_lng is not None else None
                        except (TypeError, ValueError):
                            lat_v, lng_v = None, None
                        events.append({
                            "id": item.get("id", ""),
                            "at": item.get("at", ""),
                            "place_name": item.get("place_name", ""),
                            "lat": lat_v,
                            "lng": lng_v,
                            "probability": item.get("probability"),
                            "acked": bool(item.get("acked", False)),
                        })
                except Exception:
                    continue
                if len(events) >= limit:
                    break
        except Exception:
            events = []
    return {"ok": True, "events": events}


@app.post("/api/sos/cancel")
async def sos_cancel(request: Request):
    user = auth_manager.require_user(request)
    reason = "admin_dashboard" if user["role"] == "admin" else "caregiver_dashboard"
    return engine.cancel_sos(reason=reason)


@app.post("/api/sos/ack")
async def sos_ack(request: Request, req: Optional[SosAckRequest] = None):
    user = auth_manager.require_user(request)
    name = (req.caregiver_name if req is not None else "") or user.get("display_name") or "Người thân"
    return engine.acknowledge_sos(caregiver_name=name)


@app.post("/api/caregiver/message")
async def caregiver_message(req: CaregiverMessageRequest, request: Request):
    user = auth_manager.require_user(request)
    sender = req.sender if req.sender != "Người thân" else user.get("display_name", "Người thân")
    return engine.send_caregiver_message(req.text, sender=sender, mode=req.mode)


@app.post("/api/caregiver/voice")
async def caregiver_voice(
    request: Request,
    audio: UploadFile = File(...),
    sender: str = Form(""),
):
    user = auth_manager.require_user(request)
    name = (sender or "").strip() or user.get("display_name", "Người thân")
    data = await audio.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        return {"ok": False, "error": "Đoạn ghi âm vượt quá giới hạn 5 MB."}
    return await asyncio.to_thread(
        engine.play_caregiver_audio,
        data,
        sender=name,
        content_type=audio.content_type or "audio/wav",
    )


@app.post("/api/sos/simulate")
async def sos_simulate(req: SosSimulateRequest, request: Request):
    auth_manager.require_admin(request)
    try:
        return engine.simulate_sos(req.action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imu/set_zero")
async def imu_set_zero(request: Request, req: Optional[ImuSetZeroRequest] = None):
    auth_manager.require_admin(request)
    apply_to_ai = bool(req.apply_to_ai) if req is not None else False
    try:
        return engine.imu_set_zero(apply_to_ai=apply_to_ai)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imu/reset_zero")
async def imu_reset_zero(request: Request):
    auth_manager.require_admin(request)
    try:
        return engine.imu_reset_zero()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imu/calibrate_axes")
async def imu_calibrate_axes(req: ImuCalibrateAxesRequest, request: Request):
    auth_manager.require_admin(request)
    try:
        return await asyncio.to_thread(engine.imu_calibrate_axes, req.step, req.duration_s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imu/calibrate_direction")
async def imu_calibrate_direction(req: ImuCalibrateDirectionRequest, request: Request):
    auth_manager.require_admin(request)
    try:
        return await asyncio.to_thread(
            engine.imu_calibrate_direction,
            req.direction,
            req.height_m,
            req.duration_s,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imu/set_height")
async def imu_set_height(req: ImuSetHeightRequest, request: Request):
    auth_manager.require_admin(request)
    try:
        return engine.imu_set_height(req.height_m)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imu/flip_vertical")
async def imu_flip_vertical(request: Request, req: Optional[ImuFlipVerticalRequest] = None):
    auth_manager.require_admin(request)
    flip_ai = bool(req.flip_ai_axis) if req is not None else False
    try:
        return engine.imu_flip_vertical(flip_ai_axis=flip_ai)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/vlm/status")
async def vlm_status(request: Request):
    auth_manager.require_admin(request)
    return {"ok": True, "vlm": engine.get_vlm_status()}


@app.post("/api/vlm/describe")
async def vlm_describe(request: Request, req: Optional[VlmDescribeRequest] = None):
    auth_manager.require_user(request)
    act = req.action if req is not None else "describe"
    return engine.trigger_vlm_describe(action=act)


@app.get("/api/sos/latest_image")
async def sos_latest_image(request: Request):
    auth_manager.require_user(request)
    p = engine.get_sos_latest_image_path()
    if p is not None and p.exists():
        return FileResponse(str(p), media_type="image/jpeg")
    # Fallback to latest live snapshot if no SOS image saved yet
    jpg, _fid = engine.get_latest_jpeg()
    if jpg:
        return Response(content=jpg, media_type="image/jpeg")
    return JSONResponse(status_code=404, content={"ok": False, "code": "NO_SOS_IMAGE", "error": "Chưa có ảnh SOS."})


@app.post("/api/hardware/reconnect")
async def hardware_reconnect(request: Request):
    auth_manager.require_admin(request)
    result = await asyncio.to_thread(engine.reconnect_hardware)
    return {"ok": True, "message": "Đã hoàn tất thử kết nối lại phần cứng.", **result}


@app.post("/api/hardware/camera/source")
async def camera_source(req: CameraSourceRequest, request: Request):
    auth_manager.require_admin(request)
    try:
        st = await asyncio.to_thread(engine.camera.set_source, req.mode, req.device_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "camera": st, "warnings": engine.events.get_warnings()}


@app.post("/api/hardware/simulate")
async def hardware_simulate(req: SimulateRequest, request: Request):
    auth_manager.require_admin(request)
    try:
        res = engine.set_scenario(req.scenario, distance_m=req.distance_m)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **res}


@app.post("/api/distance/mode")
async def set_distance_mode(req: DistanceModeRequest, request: Request):
    auth_manager.require_admin(request)
    try:
        res = engine.set_distance_mode(req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **res}


@app.get("/api/warnings")
async def get_warnings(request: Request):
    auth_manager.require_admin(request)
    warnings = engine.events.get_warnings()
    return {"ok": True, "count": len(warnings), "warnings": warnings}


@app.get("/api/logs")
async def get_logs(
    request: Request,
    source: Optional[str] = Query(None),
    level: Optional[str] = Query(None),
    limit: int = Query(120, ge=1, le=400),
):
    auth_manager.require_admin(request)
    return {"ok": True, "logs": engine.events.get_logs(source=source, level=level, limit=limit)}


@app.delete("/api/logs")
async def clear_logs(request: Request):
    auth_manager.require_admin(request)
    engine.events.clear_logs()
    return {"ok": True, "message": "Đã xóa nhật ký."}


@app.get("/api/alerts")
async def get_alerts(request: Request):
    auth_manager.require_user(request)
    return {"ok": True, **engine.get_alerts()}


@app.post("/api/alerts/ack")
async def ack_alerts(request: Request):
    auth_manager.require_user(request)
    unacked = engine.acknowledge_alerts()
    return {"ok": True, "unacked": unacked}


@app.get("/api/settings")
async def get_settings(request: Request):
    user = auth_manager.require_user(request)
    settings = filter_settings_for_role(engine.config_store.get_all(), user["role"])
    return {"ok": True, "settings": settings}


@app.put("/api/settings")
async def update_settings(req: SettingsUpdateRequest, request: Request):
    user = auth_manager.require_user(request)
    patch = req.model_dump(exclude_none=True)
    if user["role"] != "admin":
        forbidden = sorted(set(patch.keys()) - USER_WRITE_SETTINGS_KEYS)
        if forbidden:
            raise HTTPException(
                status_code=403,
                detail="Tài khoản người thân chỉ được chỉnh âm lượng loa, giọng nói và khoảng cách cảnh báo.",
            )
    updated = engine.update_settings(patch)
    return {
        "ok": True,
        "settings": filter_settings_for_role(updated, user["role"]),
        "message": "Đã lưu & áp dụng cài đặt thành công.",
    }


@app.post("/api/settings/reset")
async def reset_settings(request: Request):
    auth_manager.require_admin(request)
    data = engine.config_store.reset()
    engine.events.log("SYSTEM", "WARN", "Đã khôi phục cài đặt mặc định.")
    return {"ok": True, "settings": data, "message": "Đã khôi phục cài đặt mặc định."}


@app.post("/api/tts")
async def tts_speak(req: TtsRequest, request: Request):
    auth_manager.require_user(request)
    res = engine.speak_tts(req.text, priority="priority", auto=False)
    return res


# ------------------------------------------------------------------
# Video Stream & Snapshot
# ------------------------------------------------------------------
@app.get("/api/snapshot")
async def snapshot(request: Request):
    auth_manager.require_user(request)
    jpg, _fid = engine.get_latest_jpeg()
    if not jpg:
        return JSONResponse(
            status_code=503,
            content={"ok": False, "code": "NO_FRAME", "error": "Chưa có frame nào từ camera/fallback."},
        )
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/video_feed")
async def video_feed(request: Request):
    auth_manager.require_user(request)
    async def frame_generator():
        last_id = -1
        try:
            while not _is_shutting_down():
                if await request.is_disconnected():
                    break
                jpg, fid = engine.get_latest_jpeg()
                if jpg and fid != last_id:
                    last_id = fid
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                if await _sleep_or_shutdown(0.05):
                    break
        except (asyncio.CancelledError, GeneratorExit):
            return

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ------------------------------------------------------------------
# Real-time WebSocket Telemetry
# ------------------------------------------------------------------
@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    user = auth_manager.get_session(auth_manager.extract_token_from_ws(ws))
    if user is None:
        await ws.close(code=4401)
        return
    is_admin = user.get("role") == "admin"
    await ws.accept()
    try:
        while not _is_shutting_down():
            payload = engine.get_telemetry()
            if not is_admin:
                payload = filter_telemetry_for_user(payload)
            await ws.send_json(payload)
            if await _sleep_or_shutdown(0.10):
                break
        if _is_shutting_down():
            try:
                await ws.close(code=1001)
            except Exception:
                pass
    except (WebSocketDisconnect, asyncio.CancelledError):
        return
    except Exception as exc:
        logger.debug("WebSocket telemetry closed: %s", exc)


# ------------------------------------------------------------------
# Static Frontend Hosting
# ------------------------------------------------------------------
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index():
    idx = FRONTEND_DIR / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    legacy = FRONTEND_DIR / "code.html"
    if legacy.exists():
        return FileResponse(str(legacy))
    return JSONResponse({"ok": True, "message": "BlindNav Edge API running. Frontend not found."})
