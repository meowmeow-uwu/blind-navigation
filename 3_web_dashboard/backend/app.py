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
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import FRONTEND_DIR, MODEL_DEV_DIR
from .engine import EdgePipelineEngine
from .exceptions import EdgeAppError
from .finetuning import FineTuningError, FineTuningService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("blindnav.api")

engine = EdgePipelineEngine()
finetuning = FineTuningService()


# ------------------------------------------------------------------
# Pydantic Schemas
# ------------------------------------------------------------------
class SelectModelRequest(BaseModel):
    model_id: str = Field(..., min_length=1)
    conf_threshold: Optional[float] = Field(None, ge=0.05, le=0.95)
    nms_threshold: Optional[float] = Field(None, ge=0.10, le=0.95)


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
    action: str = Field("fall", pattern="^(fall|trigger|head_shake)$")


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
    ultrasonic_poll_rate_hz: Optional[int] = Field(None, ge=2, le=20)
    gps_port: Optional[str] = None
    gps_baudrate: Optional[int] = Field(None, ge=1200, le=230400)
    tts_enabled: Optional[bool] = None
    tts_cooldown_s: Optional[float] = Field(None, ge=1.0, le=30.0)
    home_lat: Optional[float] = None
    home_lng: Optional[float] = None
    geofence_radius_m: Optional[float] = Field(None, ge=10.0, le=10000.0)
    geofence_repeat_s: Optional[float] = Field(None, ge=10.0, le=300.0)
    fall_free_fall_g: Optional[float] = Field(None, ge=0.05, le=0.95)
    fall_free_fall_ms: Optional[int] = Field(None, ge=20, le=500)
    fall_impact_g: Optional[float] = Field(None, ge=1.2, le=8.0)
    fall_strong_impact_g: Optional[float] = Field(None, ge=1.5, le=8.0)
    fall_tilt_change_deg: Optional[float] = Field(None, ge=15.0, le=120.0)
    fall_still_acc_tol_g: Optional[float] = Field(None, ge=0.05, le=1.0)
    fall_still_gyro_dps: Optional[float] = Field(None, ge=5.0, le=120.0)
    fall_still_confirm_s: Optional[float] = Field(None, ge=0.2, le=10.0)
    fall_sos_countdown_s: Optional[float] = Field(None, ge=2.0, le=60.0)
    fall_cancel_gyro_dps: Optional[float] = Field(None, ge=40.0, le=300.0)
    vlm_url: Optional[str] = None
    vlm_model: Optional[str] = None
    vlm_max_size: Optional[int] = Field(None, ge=384, le=448)
    vlm_timeout_s: Optional[float] = Field(None, ge=2.0, le=30.0)
    vlm_button_pin: Optional[int] = Field(None, ge=2, le=27)
    language: Optional[str] = None
    speaker_volume: Optional[int] = Field(None, ge=0, le=100)
    target_stream_fps: Optional[int] = Field(None, ge=2, le=25)
    jpeg_quality: Optional[int] = Field(None, ge=40, le=92)
    alert_cooldown_s: Optional[float] = Field(None, ge=1.0, le=60.0)


class FineTuneUploadRequest(BaseModel):
    admin_pin: str = Field(..., max_length=128)
    filename: str = Field(..., min_length=1, max_length=240)
    image_base64: str = Field(..., min_length=16, max_length=17_000_000)


class FineTuneClassRequest(BaseModel):
    admin_pin: str = Field(..., max_length=128)
    name: str = Field(..., min_length=1, max_length=80)
    display_name: str = Field(..., min_length=1, max_length=80)
    danger: float = Field(0.50, ge=0.0, le=1.0)


class FineTuneSampleRequest(BaseModel):
    admin_pin: str = Field(..., max_length=128)
    annotations: List[Dict[str, Any]] = Field(default_factory=list, max_length=200)
    status: str = Field("pending", pattern="^(pending|approved|rejected)$")
    is_negative: bool = False


class FineTuneStartRequest(BaseModel):
    admin_pin: str = Field(..., max_length=128)
    epochs: int = Field(50, ge=1, le=300)


# ------------------------------------------------------------------
# Lifespan & FastAPI App
# ------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.start()
    yield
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
def _require_finetuning_pin(pin: str) -> None:
    try:
        finetuning.verify_pin(pin)
    except FineTuningError as exc:
        status = 503 if "chưa được bật" in str(exc) else 403
        raise HTTPException(status_code=status, detail=str(exc)) from exc


def _finetune_error(exc: FineTuningError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/api/finetuning/state")
async def finetuning_state():
    return {
        "ok": True,
        "enabled": bool(finetuning.pin),
        "classes": await asyncio.to_thread(finetuning.list_classes),
        "samples": await asyncio.to_thread(finetuning.list_samples),
        "job": await asyncio.to_thread(finetuning.current_job),
        "versions": await asyncio.to_thread(finetuning.list_versions),
    }


@app.post("/api/finetuning/samples")
async def finetuning_upload(req: FineTuneUploadRequest):
    _require_finetuning_pin(req.admin_pin)
    try:
        sample = await asyncio.to_thread(finetuning.add_image, req.filename, req.image_base64)
        try:
            boxes = await asyncio.to_thread(engine.suggest_boxes, finetuning.image_path(sample["id"]))
        except Exception as exc:
            logger.info("Could not auto-suggest boxes for %s: %s", sample["id"], exc)
            boxes = []
        classes = await asyncio.to_thread(finetuning.list_classes)
        aliases = {"bicycle": "bike", "potted plant": "plant pot"}
        class_ids = {}
        for item in classes:
            class_ids[item["name"].casefold()] = item["id"]
            class_ids[item["display_name"].casefold()] = item["id"]
        mapped = []
        for box in boxes:
            label = str(box.get("class_name", "")).casefold()
            label = aliases.get(label, label)
            if label in class_ids:
                mapped.append({**box, "class_id": class_ids[label]})
        boxes = mapped
        if boxes:
            sample = await asyncio.to_thread(finetuning.update_sample, sample["id"], boxes, "pending", False)
        sample["annotations"] = boxes
        sample["suggestion_count"] = len(boxes)
        return {"ok": True, "sample": sample}
    except FineTuningError as exc:
        raise _finetune_error(exc) from exc


@app.get("/api/finetuning/samples/{sample_id}/image")
async def finetuning_sample_image(sample_id: str):
    try:
        path = await asyncio.to_thread(finetuning.image_path, sample_id)
    except FineTuningError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(str(path), media_type="image/jpeg")


@app.put("/api/finetuning/samples/{sample_id}")
async def finetuning_update_sample(sample_id: str, req: FineTuneSampleRequest):
    _require_finetuning_pin(req.admin_pin)
    try:
        sample = await asyncio.to_thread(finetuning.update_sample, sample_id, req.annotations, req.status, req.is_negative)
        return {"ok": True, "sample": sample}
    except FineTuningError as exc:
        raise _finetune_error(exc) from exc


@app.delete("/api/finetuning/samples/{sample_id}")
async def finetuning_delete_sample(sample_id: str, request: Request):
    _require_finetuning_pin(request.headers.get("X-Admin-PIN", ""))
    try:
        await asyncio.to_thread(finetuning.delete_sample, sample_id)
        return {"ok": True}
    except FineTuningError as exc:
        raise _finetune_error(exc) from exc


@app.post("/api/finetuning/classes")
async def finetuning_add_class(req: FineTuneClassRequest):
    _require_finetuning_pin(req.admin_pin)
    try:
        item = await asyncio.to_thread(finetuning.add_class, req.name, req.display_name, req.danger)
        return {"ok": True, "class": item}
    except FineTuningError as exc:
        raise _finetune_error(exc) from exc


@app.post("/api/finetuning/train")
async def finetuning_start(req: FineTuneStartRequest):
    _require_finetuning_pin(req.admin_pin)
    try:
        job = await asyncio.to_thread(finetuning.start_training, req.epochs)
        return {"ok": True, "job": job}
    except FineTuningError as exc:
        raise _finetune_error(exc) from exc


@app.get("/api/finetuning/jobs")
async def finetuning_jobs(limit: int = Query(100, ge=1, le=500)):
    return {"ok": True, "jobs": await asyncio.to_thread(finetuning.list_jobs, limit)}


@app.get("/api/finetuning/jobs/{job_id}")
async def finetuning_job(job_id: str):
    job = await asyncio.to_thread(finetuning.get_job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy job fine-tuning.")
    return {"ok": True, "job": job}


@app.websocket("/ws/finetuning/{job_id}")
async def ws_finetuning(ws: WebSocket, job_id: str):
    await ws.accept()
    try:
        while True:
            job = await asyncio.to_thread(finetuning.current_job)
            await ws.send_json({"job": job if job and job["id"] == job_id else None})
            if job and job["id"] == job_id and job["status"] in {"completed", "failed"}:
                return
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return
    except Exception as exc:
        logger.debug("Fine-tuning WebSocket closed: %s", exc)


@app.get("/api/health")
async def health():
    warnings = engine.events.get_warnings()
    return {
        "ok": True,
        "status": "degraded" if warnings else "healthy",
        "warning_count": len(warnings),
        "timestamp": time.time(),
    }


@app.get("/api/status")
async def status():
    return {"ok": True, "data": engine.get_telemetry()}


@app.get("/api/models")
async def list_models():
    await asyncio.to_thread(engine.registry.refresh)
    active = engine.get_active_model_info()
    items = engine.registry.list_models()
    for it in items:
        it["active"] = (it["id"] == active["id"])
    return {"ok": True, "active_model_id": active["id"], "active": active, "models": items}


@app.post("/api/models/select")
async def select_model(req: SelectModelRequest):
    info = await asyncio.to_thread(
        engine.select_model,
        req.model_id,
        conf_threshold=req.conf_threshold,
        nms_threshold=req.nms_threshold,
    )
    return {"ok": True, "active": info, "message": f"Đã chuyển sang model: {info['name']}"}


@app.get("/api/training/models")
async def training_models():
    models = await asyncio.to_thread(training_manager.list_models)
    return {
        "ok": True,
        "training_available": check_runtime_available("pytorch"),
        "models": models,
    }


@app.post("/api/training/jobs", status_code=202)
async def create_training_job(
    images: List[UploadFile] = File(...),
    model_id: str = Form(..., min_length=1),
    epochs: int = Form(50, ge=1, le=300),
    imgsz: int = Form(320),
):
    if not check_runtime_available("pytorch"):
        raise HTTPException(
            status_code=503,
            detail="Máy chủ chưa cài Ultralytics/PyTorch nên chưa thể fine-tuning.",
        )
    if imgsz not in {320, 640}:
        raise HTTPException(status_code=422, detail="imgsz chỉ hỗ trợ 320 hoặc 640.")
    if not images:
        raise HTTPException(status_code=422, detail="Tải lên ít nhất một ảnh.")
    if len(images) > MAX_UPLOAD_IMAGES:
        raise HTTPException(status_code=413, detail=f"Mỗi lần tải tối đa {MAX_UPLOAD_IMAGES} ảnh.")

    await asyncio.to_thread(engine.registry.refresh)
    spec = engine.registry.get(model_id)
    if spec is None or spec.runtime != "pytorch":
        raise HTTPException(status_code=400, detail="Chọn một model PyTorch (.pt) để fine-tuning.")
    if not spec.available or not Path(spec.path).is_file():
        raise HTTPException(status_code=503, detail=f"Model {spec.name} không sẵn sàng trên máy chủ.")
    if not spec.classes:
        raise HTTPException(status_code=503, detail=f"Model {spec.name} thiếu thông tin class để tự gán nhãn.")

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
        try:
            job = training_manager.start(
                image_paths=image_paths,
                model_id=spec.id,
                model_path=Path(spec.path),
                model_name=spec.name,
                model_family=spec.family,
                class_names=list(spec.classes),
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
async def list_training_jobs():
    return {"ok": True, "jobs": training_manager.list_jobs()}


@app.get("/api/training/jobs/{job_id}")
async def get_training_job(job_id: str):
    job = training_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ fine-tuning.")
    return {"ok": True, "job": job}


@app.get("/api/trackers")
async def list_trackers():
    active = engine.tracker.get_active_info()
    return {"ok": True, "active_tracker_id": active["id"], "active": active, "trackers": engine.tracker.get_catalog()}


@app.post("/api/trackers/select")
async def select_tracker(req: SelectTrackerRequest):
    info = engine.select_tracker(
        req.tracker_id,
        max_age=req.max_age,
        min_hits=req.min_hits,
        iou_threshold=req.iou_threshold,
    )
    return {"ok": True, "active": info, "message": f"Đã chuyển sang tracker: {info['name']}"}


@app.get("/api/hardware")
async def hardware_status():
    return {
        "ok": True,
        "camera": engine.camera.get_status(),
        "ultrasonic": engine.ultrasonic.get_status(),
        "gps": engine.gps.get_status(),
        "mpu6050": (
            engine._mpu.get_status()
            if engine._mpu is not None
            else {"name": "IMU MPU-6050 (GY-521)", "status": "warning", "available": False, "simulated": True}
        ),
        "vlm_button": engine.vlm_button.get_status(),
        "system": engine.sys_mon.get_metrics(),
        "warnings": engine.events.get_warnings(),
    }


@app.get("/api/sos/status")
async def sos_status():
    return {"ok": True, **engine.get_sos_status()}


@app.post("/api/sos/cancel")
async def sos_cancel():
    return engine.cancel_sos(reason="manual_dashboard")


@app.post("/api/sos/simulate")
async def sos_simulate(req: SosSimulateRequest):
    try:
        return engine.simulate_sos(req.action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/vlm/status")
async def vlm_status():
    return {"ok": True, "vlm": engine.get_vlm_status()}


@app.post("/api/vlm/describe")
async def vlm_describe(req: Optional[VlmDescribeRequest] = None):
    act = req.action if req is not None else "describe"
    return engine.trigger_vlm_describe(action=act)


@app.get("/api/sos/latest_image")
async def sos_latest_image():
    p = engine.get_sos_latest_image_path()
    if p is not None and p.exists():
        return FileResponse(str(p), media_type="image/jpeg")
    # Fallback to latest live snapshot if no SOS image saved yet
    jpg, _fid = engine.get_latest_jpeg()
    if jpg:
        return Response(content=jpg, media_type="image/jpeg")
    return JSONResponse(status_code=404, content={"ok": False, "code": "NO_SOS_IMAGE", "error": "Chưa có ảnh SOS."})


@app.post("/api/hardware/reconnect")
async def hardware_reconnect():
    result = await asyncio.to_thread(engine.reconnect_hardware)
    return {"ok": True, "message": "Đã hoàn tất thử kết nối lại phần cứng.", **result}


@app.post("/api/hardware/camera/source")
async def camera_source(req: CameraSourceRequest):
    try:
        st = await asyncio.to_thread(engine.camera.set_source, req.mode, req.device_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "camera": st, "warnings": engine.events.get_warnings()}


@app.post("/api/hardware/simulate")
async def hardware_simulate(req: SimulateRequest):
    try:
        res = engine.set_scenario(req.scenario, distance_m=req.distance_m)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **res}


@app.post("/api/distance/mode")
async def set_distance_mode(req: DistanceModeRequest):
    try:
        res = engine.set_distance_mode(req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **res}


@app.post("/api/gps/set_home")
async def gps_set_home():
    engine.gps.set_home()
    data = engine.gps.get_data()
    engine.config_store.update({"home_lat": data["home_lat"], "home_lng": data["home_lng"]})
    engine.events.log("GPS", "INFO", f"Đã đặt Tâm An toàn tại {data['home_lat']}, {data['home_lng']}")
    return {"ok": True, "gps": data}


@app.get("/api/warnings")
async def get_warnings():
    warnings = engine.events.get_warnings()
    return {"ok": True, "count": len(warnings), "warnings": warnings}


@app.get("/api/logs")
async def get_logs(
    source: Optional[str] = Query(None),
    level: Optional[str] = Query(None),
    limit: int = Query(120, ge=1, le=400),
):
    return {"ok": True, "logs": engine.events.get_logs(source=source, level=level, limit=limit)}


@app.delete("/api/logs")
async def clear_logs():
    engine.events.clear_logs()
    return {"ok": True, "message": "Đã xóa nhật ký."}


@app.get("/api/alerts")
async def get_alerts():
    return {"ok": True, **engine.get_alerts()}


@app.post("/api/alerts/ack")
async def ack_alerts():
    unacked = engine.acknowledge_alerts()
    return {"ok": True, "unacked": unacked}


@app.get("/api/settings")
async def get_settings():
    return {"ok": True, "settings": engine.config_store.get_all()}


@app.put("/api/settings")
async def update_settings(req: SettingsUpdateRequest):
    patch = req.model_dump(exclude_none=True)
    updated = engine.update_settings(patch)
    return {"ok": True, "settings": updated, "message": "Đã lưu & áp dụng cài đặt thành công."}


@app.post("/api/settings/reset")
async def reset_settings():
    data = engine.config_store.reset()
    engine.events.log("SYSTEM", "WARN", "Đã khôi phục cài đặt mặc định.")
    return {"ok": True, "settings": data, "message": "Đã khôi phục cài đặt mặc định."}


@app.post("/api/tts")
async def tts_speak(req: TtsRequest):
    res = engine.speak_tts(req.text, priority="priority", auto=False)
    return res


# ------------------------------------------------------------------
# Video Stream & Snapshot
# ------------------------------------------------------------------
@app.get("/api/snapshot")
async def snapshot():
    jpg, _fid = engine.get_latest_jpeg()
    if not jpg:
        return JSONResponse(
            status_code=503,
            content={"ok": False, "code": "NO_FRAME", "error": "Chưa có frame nào từ camera/fallback."},
        )
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/video_feed")
async def video_feed():
    async def frame_generator():
        last_id = -1
        while True:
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
            await asyncio.sleep(0.05)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ------------------------------------------------------------------
# Real-time WebSocket Telemetry
# ------------------------------------------------------------------
@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            payload = engine.get_telemetry()
            await ws.send_json(payload)
            await asyncio.sleep(0.30)
    except WebSocketDisconnect:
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
