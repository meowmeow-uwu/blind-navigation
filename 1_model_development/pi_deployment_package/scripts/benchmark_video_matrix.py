#!/usr/bin/env python3
"""Benchmark an offline video through decode, preprocess, inference, and postprocess."""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import ncnn
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_matrix import CONFIGS
from models.onnx_detector import (
    ONNXDetector,
    letterbox,
    postprocess_raw_output,
    preprocess,
)


def latency_summary(samples: list[float]) -> dict:
    if not samples:
        return {key: None for key in ("mean_ms", "p50_ms", "p95_ms", "p99_ms")}
    return {
        "mean_ms": round(float(np.mean(samples)), 3),
        "p50_ms": round(float(np.percentile(samples, 50)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "p99_ms": round(float(np.percentile(samples, 99)), 3),
    }


def load_pipeline(config: str, threads: int):
    model, backend, precision, _ = config.split("_")
    if backend == "onnx":
        model_dir = ROOT / "weights" / ("onnx" if precision == "fp32" else "int8")
        model_path = model_dir / f"{model}_320_{precision}.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        detector = ONNXDetector(str(model_path), session_options=options)

        def process_frame(frame: np.ndarray) -> dict:
            started = time.perf_counter()
            tensor, ratio, pad = preprocess(
                frame, (detector.input_height, detector.input_width)
            )
            preprocess_ms = (time.perf_counter() - started) * 1000

            started = time.perf_counter()
            output = detector.session.run(
                [detector.output_name],
                {detector.input_name: tensor},
            )[0]
            inference_ms = (time.perf_counter() - started) * 1000

            started = time.perf_counter()
            if detector.output_format == "end2end":
                detections = detector._postprocess_end2end(
                    output, ratio, pad, frame.shape[:2], 0.25
                )
            else:
                detections = postprocess_raw_output(
                    output, ratio, pad, frame.shape[:2], 0.25, 0.45,
                    detector.class_names,
                )
            postprocess_ms = (time.perf_counter() - started) * 1000
            return {
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "postprocess_ms": postprocess_ms,
                "detection_count": len(detections),
            }

    else:
        model_dir = ROOT / "weights" / "ncnn" / f"{model}_ncnn_fp32"
        param_path = model_dir / "model.ncnn.param"
        bin_path = model_dir / "model.ncnn.bin"
        net = ncnn.Net()
        net.opt.num_threads = threads
        net.opt.use_vulkan_compute = False
        if net.load_param(str(param_path)) != 0 or net.load_model(str(bin_path)) != 0:
            raise RuntimeError(f"Failed to load NCNN model: {model_dir}")

        def process_frame(frame: np.ndarray) -> dict:
            started = time.perf_counter()
            letterboxed, ratio, pad = letterbox(frame, (320, 320))
            tensor = ncnn.Mat.from_pixels(
                letterboxed,
                ncnn.Mat.PixelType.PIXEL_BGR2RGB,
                letterboxed.shape[1],
                letterboxed.shape[0],
            )
            tensor.substract_mean_normalize(
                [0.0, 0.0, 0.0], [1 / 255.0, 1 / 255.0, 1 / 255.0]
            )
            preprocess_ms = (time.perf_counter() - started) * 1000

            extractor = net.create_extractor()
            if extractor.input("in0", tensor) != 0:
                raise RuntimeError("NCNN input binding failed")
            started = time.perf_counter()
            status, output = extractor.extract("out0")
            inference_ms = (time.perf_counter() - started) * 1000
            if status != 0:
                raise RuntimeError(f"NCNN extract failed: {status}")

            started = time.perf_counter()
            detections = postprocess_raw_output(
                np.asarray(output), ratio, pad, frame.shape[:2], 0.25, 0.45
            )
            postprocess_ms = (time.perf_counter() - started) * 1000
            return {
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "postprocess_ms": postprocess_ms,
                "detection_count": len(detections),
            }

    return process_frame


def run_video(config: str, video_path: Path, warmup_frames: int, threads: int, output_dir: Path) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    process_frame = load_pipeline(config, threads)

    for _ in range(warmup_frames):
        ok, frame = capture.read()
        if not ok:
            break
        process_frame(frame)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    rows = []
    decode_failures = 0
    pipeline_failures = 0
    wall_started = time.perf_counter()
    while True:
        decode_started = time.perf_counter()
        ok, frame = capture.read()
        decode_ms = (time.perf_counter() - decode_started) * 1000
        if not ok:
            if expected_frames and len(rows) + decode_failures + pipeline_failures < expected_frames:
                decode_failures += 1
            break

        try:
            stages = process_frame(frame)
        except Exception as error:
            pipeline_failures += 1
            rows.append({"decode_ms": decode_ms, "error": str(error)})
            continue

        model_ms = (
            stages["preprocess_ms"]
            + stages["inference_ms"]
            + stages["postprocess_ms"]
        )
        rows.append({
            "decode_ms": decode_ms,
            **stages,
            "total_model_ms": model_ms,
            "total_frame_ms": decode_ms + model_ms,
        })
    wall_seconds = time.perf_counter() - wall_started
    capture.release()

    processed = [row for row in rows if "error" not in row]
    processed_frames = len(processed)
    decoded_frames = processed_frames + pipeline_failures
    dropped_frames = max(0, expected_frames - processed_frames) if expected_frames else pipeline_failures + decode_failures
    video_duration = expected_frames / video_fps if expected_frames and video_fps > 0 else 0.0

    stage_names = (
        "decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms",
        "total_model_ms", "total_frame_ms",
    )
    summaries = {
        stage: latency_summary([row[stage] for row in processed])
        for stage in stage_names
    }
    processing_fps = processed_frames / wall_seconds if wall_seconds > 0 else 0.0
    real_time_factor = video_duration / wall_seconds if wall_seconds > 0 and video_duration > 0 else None

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = output_dir / f"{config}_frames.csv"
    with raw_csv.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=(
            "frame", "decode_ms", "preprocess_ms", "inference_ms",
            "postprocess_ms", "total_model_ms", "total_frame_ms", "detection_count", "error",
        ))
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow({"frame": index, **row})

    result = {
        "config": config,
        "video": str(video_path),
        "video_info": {
            "width": width,
            "height": height,
            "fps": video_fps,
            "duration_seconds": round(video_duration, 3),
            "expected_frames": expected_frames,
        },
        "schedule": {"warmup_frames": warmup_frames, "threads": threads},
        "timing_scope": "video_decode_plus_preprocess_inference_postprocess_sequential_offline",
        "processing": {
            "decoded_frames": decoded_frames,
            "processed_frames": processed_frames,
            "dropped_frames": dropped_frames,
            "decode_failures": decode_failures,
            "pipeline_failures": pipeline_failures,
            "processing_wall_seconds": round(wall_seconds, 3),
            "processing_fps": round(processing_fps, 3),
            "real_time_factor": round(real_time_factor, 4) if real_time_factor is not None else None,
            "real_time_factor_definition": "video_duration_seconds / processing_wall_seconds; >1 means faster than real time",
            "latency": summaries,
        },
        "raw_csv": raw_csv.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    result_path = output_dir / f"{config}_video_results.json"
    result_path.write_text(json.dumps(result, indent=2))
    print(
        f"{config}: processed={processed_frames}/{expected_frames}, "
        f"dropped={dropped_frames}, processing_fps={processing_fps:.2f}, "
        f"RTF={real_time_factor:.3f}"
    )
    print(f"Saved {result_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run_video(args.config, args.video, args.warmup_frames, args.threads, args.output)


if __name__ == "__main__":
    main()
