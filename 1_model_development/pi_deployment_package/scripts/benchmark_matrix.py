#!/usr/bin/env python3
"""Measure runtime-only and full model-pipeline latency on Raspberry Pi."""

import argparse
import csv
import gc
import json
import sys
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import ncnn
import numpy as np
import onnxruntime as ort
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.onnx_detector import ONNXDetector, letterbox, postprocess_raw_output, preprocess

MODELS = ("yolov8n", "yolov9t", "yolov12n", "yolov26n")
CONFIGS = tuple(
    f"{model}_{backend}_{precision}_320"
    for model in MODELS
    for backend, precision in (("onnx", "fp32"), ("onnx", "int8"), ("ncnn", "fp32"))
)


def get_temperature_c() -> float | None:
    try:
        return round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 2)
    except (OSError, ValueError):
        return None


def get_throttle_state() -> dict:
    try:
        result = subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=3
        )
        if result.returncode != 0:
            return {"available": False, "code": None}
        code = int(result.stdout.strip().split("=")[-1], 16)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"available": False, "code": None}

    return {
        "available": True,
        "code": hex(code),
        "undervoltage_current": bool(code & 0x1),
        "throttled_current": bool(code & 0x2),
        "undervoltage_since_boot": bool(code & 0x10000),
        "throttled_since_boot": bool(code & 0x20000),
    }


def percentiles(values: list[float]) -> dict:
    return {
        "mean": round(float(np.mean(values)), 3),
        "p50": round(float(np.percentile(values, 50)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "p99": round(float(np.percentile(values, 99)), 3),
    }


def load_config(config: str, threads: int):
    model, backend, precision, _ = config.split("_")
    if backend == "onnx":
        artifact_dir = ROOT / "weights" / ("onnx" if precision == "fp32" else "int8")
        model_path = artifact_dir / f"{model}_320_{precision}.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        size_bytes = model_path.stat().st_size

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        detector = ONNXDetector(str(model_path), session_options=options)

        def run_pipeline(image: np.ndarray) -> tuple[float, float]:
            image_tensor, ratio, pad = preprocess(
                image, (detector.input_height, detector.input_width)
            )
            start = time.perf_counter()
            output = detector.session.run(
                [detector.output_name],
                {detector.input_name: image_tensor},
            )[0]
            runtime_ms = (time.perf_counter() - start) * 1000
            if detector.output_format == "end2end":
                detector._postprocess_end2end(
                    output, ratio, pad, image.shape[:2], 0.25
                )
            else:
                postprocess_raw_output(
                    output, ratio, pad, image.shape[:2], 0.25, 0.45,
                    detector.class_names,
                )
            return runtime_ms, output

    else:
        model_dir = ROOT / "weights" / "ncnn" / f"{model}_ncnn_fp32"
        param_path = model_dir / "model.ncnn.param"
        bin_path = model_dir / "model.ncnn.bin"
        if not param_path.is_file() or not bin_path.is_file():
            raise FileNotFoundError(model_dir)
        size_bytes = param_path.stat().st_size + bin_path.stat().st_size

        net = ncnn.Net()
        net.opt.num_threads = threads
        net.opt.use_vulkan_compute = False
        if net.load_param(str(param_path)) != 0 or net.load_model(str(bin_path)) != 0:
            raise RuntimeError(f"Failed to load NCNN model: {model_dir}")

        def run_pipeline(image: np.ndarray) -> tuple[float, float]:
            image_letterboxed, ratio, pad = letterbox(
                image, (320, 320)
            )
            image_mat = ncnn.Mat.from_pixels(
                image_letterboxed,
                ncnn.Mat.PixelType.PIXEL_BGR2RGB,
                image_letterboxed.shape[1],
                image_letterboxed.shape[0],
            )
            image_mat.substract_mean_normalize(
                [0.0, 0.0, 0.0], [1 / 255.0, 1 / 255.0, 1 / 255.0]
            )
            extractor = net.create_extractor()
            if extractor.input("in0", image_mat) != 0:
                raise RuntimeError("NCNN input binding failed")
            start = time.perf_counter()
            status, output = extractor.extract("out0")
            runtime_ms = (time.perf_counter() - start) * 1000
            if status != 0:
                raise RuntimeError(f"NCNN extract failed: {status}")
            postprocess_raw_output(
                np.asarray(output), ratio, pad, image.shape[:2], 0.25, 0.45
            )
            return runtime_ms, output

    return run_pipeline, size_bytes


def run_benchmark(args: argparse.Namespace) -> dict:
    config = args.config
    model_name = config.split("_")[0]
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Could not read benchmark image: {args.image}")

    run_pipeline, model_size_bytes = load_config(config, args.threads)
    process = psutil.Process()
    sample_every = max(1, args.runs // 100)
    repeats = []

    for repeat in range(1, args.repeats + 1):
        for _ in range(args.warmup):
            run_pipeline(image)

        total_latencies = []
        runtime_latencies = []
        system_cpu = []
        process_cpu = []
        peak_rss = process.memory_info().rss
        psutil.cpu_percent(interval=None)
        process.cpu_percent(interval=None)
        start_temperature = get_temperature_c()
        throttle_start = get_throttle_state()

        csv_path = args.output / f"{config}_rep{repeat}_raw.csv"
        args.output.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["iteration", "runtime_ms", "total_model_ms"])
            for iteration in range(args.runs):
                start = time.perf_counter()
                runtime_ms, _ = run_pipeline(image)
                total_ms = (time.perf_counter() - start) * 1000
                runtime_latencies.append(runtime_ms)
                total_latencies.append(total_ms)
                writer.writerow([iteration, round(runtime_ms, 4), round(total_ms, 4)])

                if iteration % sample_every == 0 or iteration == args.runs - 1:
                    system_cpu.append(psutil.cpu_percent(interval=None))
                    process_cpu.append(process.cpu_percent(interval=None))
                    peak_rss = max(peak_rss, process.memory_info().rss)

        end_temperature = get_temperature_c()
        throttle_end = get_throttle_state()
        invalid_reasons = []
        if len(total_latencies) != args.runs:
            invalid_reasons.append(f"Incomplete runs: {len(total_latencies)}/{args.runs}")
        active_throttle = any(
            state.get("throttled_current") or state.get("undervoltage_current")
            for state in (throttle_start, throttle_end)
        )
        if active_throttle:
            invalid_reasons.append("Throttling or undervoltage active during repeat")
        if end_temperature is not None and end_temperature > 82:
            invalid_reasons.append(f"Temperature exceeded 82C: {end_temperature}C")

        repeats.append({
            "repeat": repeat,
            "status": "invalid" if invalid_reasons else "valid",
            "invalid_reasons": invalid_reasons,
            "measured_runs": len(total_latencies),
            "latency_ms": {
                "runtime_only": percentiles(runtime_latencies),
                "total_model": percentiles(total_latencies),
            },
            "resources": {
                "peak_process_rss_mb": round(peak_rss / (1024 * 1024), 2),
                "process_cpu_mean_percent": round(float(np.mean(process_cpu)), 2),
                "process_cpu_p95_percent": round(float(np.percentile(process_cpu, 95)), 2),
                "system_cpu_mean_percent": round(float(np.mean(system_cpu)), 2),
                "system_cpu_p95_percent": round(float(np.percentile(system_cpu, 95)), 2),
                "temperature_start_c": start_temperature,
                "temperature_end_c": end_temperature,
                "throttling_start": throttle_start,
                "throttling_end": throttle_end,
            },
            "raw_csv": csv_path.name,
        })
        print(
            f"{config} repeat {repeat}/{args.repeats}: "
            f"total p50={percentiles(total_latencies)['p50']:.2f} ms, "
            f"runtime p50={percentiles(runtime_latencies)['p50']:.2f} ms, "
            f"status={repeats[-1]['status']}"
        )

    return {
        "config": config,
        "model": model_name,
        "backend": "ncnn" if "_ncnn_" in config else "onnx",
        "precision": "int8" if "_int8_" in config else "fp32",
        "input_size": 320,
        "threads": args.threads,
        "warmup": args.warmup,
        "runs_per_repeat": args.runs,
        "repeats_count": args.repeats,
        "timing_scope": "runtime_only_and_total_model_preprocess_inference_postprocess_excluding_image_decode",
        "model_size_bytes": model_size_bytes,
        "model_size_mb": round(model_size_bytes / (1024 * 1024), 3),
        "status": "valid" if all(row["status"] == "valid" for row in repeats) else "invalid",
        "repeats": repeats,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--image", type=Path, default=ROOT / "assets" / "sample_rod.jpg")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    result = run_benchmark(args)
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / f"{args.config}_benchmark_results.json"
    result_path.write_text(json.dumps(result, indent=2))
    print(f"Saved {result_path}")
    gc.collect()


if __name__ == "__main__":
    main()
