#!/usr/bin/env python3
"""Phase B hardware benchmark on Raspberry Pi 4B (Section 15 protocol).

Compares final deployment artifacts on identical hardware and protocol:
  - YOLO12n ONNX FP32 320   (baseline; C1 improved deferred)
  - YOLO26n ONNX INT8 320   (baseline vs improved kd_sat)
  - YOLO26n NCNN FP32 320   (baseline vs improved kd_sat)

Protocol (Section 15):
  input_size: 320, batch: 1, threads: 4, warmup: 50,
  runs_per_repeat: 1000, repeats: 3, render: false,
  image_decode: outside_timer.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import ncnn
import numpy as np
import onnxruntime as ort
import psutil

REPO_ROOT = Path(__file__).resolve().parents[3]
PI_PKG_ROOT = REPO_ROOT / "pi_deployment_package"
DEV_ROOT = REPO_ROOT / "blind-navigation" / "1_model_development"
sys.path.insert(0, str(PI_PKG_ROOT))

from models.onnx_detector import ONNXDetector, letterbox, postprocess_raw_output, preprocess

DEFAULT_IMAGE = PI_PKG_ROOT / "assets" / "sample_rod.jpg"
DEFAULT_OUTPUT_JSON = DEV_ROOT / "reports" / "improvement" / "pi_benchmark_comparison.json"
DEFAULT_RAW_DIR = DEV_ROOT / "reports" / "improvement" / "pi_benchmark_raw"
IMPROVED_Y26_DIR = (
    DEV_ROOT
    / "weights"
    / "improved"
    / "yolov26n"
    / "yolov26n_kd_sat_full_20261126T031347Z"
)
IMPROVED_Y12_DIR = (
    DEV_ROOT
    / "weights"
    / "improved"
    / "yolov12n"
    / "yolov12n_winner_confirm_full_20261219T163205Z"
)

ARTIFACT_SPECS = [
    {
        "id": "yolov26n_onnx_int8_320_baseline",
        "group": "yolo26n_onnx_int8_320",
        "role": "baseline",
        "model": "yolov26n",
        "backend": "onnx",
        "precision": "int8",
        "path": PI_PKG_ROOT / "weights" / "int8" / "yolov26n_320_int8.onnx",
    },
    {
        "id": "yolov26n_onnx_int8_320_improved_kd_sat",
        "group": "yolo26n_onnx_int8_320",
        "role": "improved",
        "model": "yolov26n",
        "variant": "yolov26n_kd_sat_full_20261126T031347Z",
        "backend": "onnx",
        "precision": "int8",
        "path": IMPROVED_Y26_DIR / "yolov26n_yolov26n_kd_sat_full_20261126T031347Z_320_int8.onnx",
    },
    {
        "id": "yolov26n_ncnn_fp32_320_baseline",
        "group": "yolo26n_ncnn_fp32_320",
        "role": "baseline",
        "model": "yolov26n",
        "backend": "ncnn",
        "precision": "fp32",
        "path": PI_PKG_ROOT / "weights" / "ncnn" / "yolov26n_ncnn_fp32",
    },
    {
        "id": "yolov26n_ncnn_fp32_320_improved_kd_sat",
        "group": "yolo26n_ncnn_fp32_320",
        "role": "improved",
        "model": "yolov26n",
        "variant": "yolov26n_kd_sat_full_20261126T031347Z",
        "backend": "ncnn",
        "precision": "fp32",
        "path": IMPROVED_Y26_DIR / "yolov26n_yolov26n_kd_sat_full_20261126T031347Z_320_ncnn_fp32",
    },
    {
        "id": "yolov12n_onnx_fp32_320_baseline",
        "group": "yolo12n_onnx_fp32_320",
        "role": "baseline",
        "model": "yolov12n",
        "backend": "onnx",
        "precision": "fp32",
        "path": PI_PKG_ROOT / "weights" / "onnx" / "yolov12n_320_fp32.onnx",
    },
    {
        "id": "yolov12n_onnx_fp32_320_improved_c1",
        "group": "yolo12n_onnx_fp32_320",
        "role": "improved",
        "model": "yolov12n",
        "variant": "yolov12n_winner_confirm_full_20261219T163205Z",
        "backend": "onnx",
        "precision": "fp32",
        "path": IMPROVED_Y12_DIR / "yolov12n_yolov12n_winner_confirm_full_20261219T163205Z_320_fp32.onnx",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_temperature_c() -> float | None:
    try:
        return round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()) / 1000.0, 2)
    except (OSError, ValueError):
        return None


def get_throttle_state() -> dict[str, Any]:
    try:
        res = subprocess.run(
            ["vcgencmd", "get_throttled"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode != 0:
            return {"available": False, "code": None}
        code = int(res.stdout.strip().split("=")[-1], 16)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"available": False, "code": None}

    return {
        "available": True,
        "code": hex(code),
        "undervoltage_current": bool(code & 0x1),
        "freq_capped_current": bool(code & 0x2),
        "throttled_current": bool(code & 0x4),
        "soft_temp_limit_current": bool(code & 0x8),
        "undervoltage_since_boot": bool(code & 0x10000),
        "freq_capped_since_boot": bool(code & 0x20000),
        "throttled_since_boot": bool(code & 0x40000),
        "soft_temp_limit_since_boot": bool(code & 0x80000),
    }


def get_arm_clock_mhz() -> float | None:
    try:
        res = subprocess.run(
            ["vcgencmd", "measure_clock", "arm"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and "=" in res.stdout:
            hz = int(res.stdout.strip().split("=")[-1])
            return round(hz / 1e6, 2)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def get_device_model() -> str | None:
    try:
        return Path("/proc/device-tree/model").read_text().strip("\x00\n ")
    except OSError:
        return None


def get_cpu_governor() -> str | None:
    try:
        return Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return None


def percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def load_artifact_runner(spec: dict[str, Any], input_size: int, threads: int):
    backend = spec["backend"]
    path: Path = spec["path"]

    if backend == "onnx":
        if not path.is_file():
            raise FileNotFoundError(f"ONNX artifact not found: {path}")
        size_bytes = path.stat().st_size
        hashes = {path.name: sha256_file(path)}

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        detector = ONNXDetector(str(path), session_options=opts)

        def run_once(image: np.ndarray) -> tuple[float, list[int], str, bool]:
            image_tensor, ratio, pad = preprocess(
                image, (detector.input_height, detector.input_width)
            )
            t0 = time.perf_counter()
            output = detector.session.run(
                [detector.output_name],
                {detector.input_name: image_tensor},
            )[0]
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            arr = np.asarray(output)
            finite = bool(np.isfinite(arr).all())
            if detector.output_format == "end2end":
                detector._postprocess_end2end(output, ratio, pad, image.shape[:2], 0.25)
            else:
                postprocess_raw_output(
                    output, ratio, pad, image.shape[:2], 0.25, 0.45, detector.class_names
                )
            return runtime_ms, list(arr.shape), detector.output_format, finite

        return run_once, size_bytes, hashes, detector.output_format

    param_path = path / "model.ncnn.param"
    bin_path = path / "model.ncnn.bin"
    if not param_path.is_file() or not bin_path.is_file():
        raise FileNotFoundError(f"NCNN artifact incomplete: {path}")
    size_bytes = param_path.stat().st_size + bin_path.stat().st_size
    hashes = {
        param_path.name: sha256_file(param_path),
        bin_path.name: sha256_file(bin_path),
    }

    net = ncnn.Net()
    net.opt.num_threads = threads
    net.opt.use_vulkan_compute = False
    if net.load_param(str(param_path)) != 0 or net.load_model(str(bin_path)) != 0:
        raise RuntimeError(f"Failed to load NCNN model: {path}")

    def run_once(image: np.ndarray) -> tuple[float, list[int], str, bool]:
        image_letterboxed, ratio, pad = letterbox(image, (input_size, input_size))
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
        t0 = time.perf_counter()
        status, output = extractor.extract("out0")
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        if status != 0:
            raise RuntimeError(f"NCNN extract failed: {status}")
        arr = np.asarray(output)
        finite = bool(np.isfinite(arr).all())
        postprocess_raw_output(arr, ratio, pad, image.shape[:2], 0.25, 0.45)
        return runtime_ms, list(arr.shape), "ncnn_raw", finite

    return run_once, size_bytes, hashes, "ncnn_raw"


def benchmark_artifact(
    spec: dict[str, Any],
    image: np.ndarray,
    warmup: int,
    runs: int,
    repeats: int,
    input_size: int,
    threads: int,
    raw_dir: Path,
) -> dict[str, Any]:
    gc.collect()
    run_once, size_bytes, hashes, output_format = load_artifact_runner(spec, input_size, threads)
    proc = psutil.Process()
    sample_every = max(1, runs // 100)

    repeat_rows: list[dict[str, Any]] = []
    observed_shapes: set[tuple[int, ...]] = set()
    any_nonfinite = False
    all_runtime: list[float] = []
    all_total: list[float] = []

    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Benchmarking {spec['id']} ({spec['backend']} {spec['precision']}, {size_bytes / (1024*1024):.3f} MB) ===", flush=True)

    for rep in range(1, repeats + 1):
        for _ in range(warmup):
            _, shape, _, finite = run_once(image)
            observed_shapes.add(tuple(shape))
            if not finite:
                any_nonfinite = True

        runtime_lats: list[float] = []
        total_lats: list[float] = []
        sys_cpu: list[float] = []
        proc_cpu: list[float] = []
        peak_rss = proc.memory_info().rss

        psutil.cpu_percent(interval=None)
        proc.cpu_percent(interval=None)
        temp_start = get_temperature_c()
        throttle_start = get_throttle_state()
        clock_start = get_arm_clock_mhz()

        csv_path = raw_dir / f"{spec['id']}_rep{rep}_raw.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "runtime_ms", "total_model_ms", "is_finite"])
            for idx in range(runs):
                t0 = time.perf_counter()
                rt_ms, shape, _, finite = run_once(image)
                tot_ms = (time.perf_counter() - t0) * 1000.0
                observed_shapes.add(tuple(shape))
                if not finite:
                    any_nonfinite = True
                runtime_lats.append(rt_ms)
                total_lats.append(tot_ms)
                writer.writerow([idx, round(rt_ms, 4), round(tot_ms, 4), int(finite)])

                if idx % sample_every == 0 or idx == runs - 1:
                    sys_cpu.append(psutil.cpu_percent(interval=None))
                    proc_cpu.append(proc.cpu_percent(interval=None))
                    peak_rss = max(peak_rss, proc.memory_info().rss)

        temp_end = get_temperature_c()
        throttle_end = get_throttle_state()
        clock_end = get_arm_clock_mhz()

        all_runtime.extend(runtime_lats)
        all_total.extend(total_lats)

        invalid_reasons: list[str] = []
        if len(total_lats) != runs:
            invalid_reasons.append(f"Incomplete runs: {len(total_lats)}/{runs}")
        if any_nonfinite:
            invalid_reasons.append("NaN/Inf detected in model output")
        if any(
            s.get("undervoltage_current") or s.get("throttled_current") or s.get("freq_capped_current")
            for s in (throttle_start, throttle_end)
        ):
            invalid_reasons.append("Active throttling/undervoltage/freq-cap during repeat")
        if temp_end is not None and temp_end > 82.0:
            invalid_reasons.append(f"Temperature exceeded 82C: {temp_end}C")

        rt_stats = percentiles(runtime_lats)
        tot_stats = percentiles(total_lats)
        rep_row = {
            "repeat": rep,
            "status": "invalid" if invalid_reasons else "valid",
            "invalid_reasons": invalid_reasons,
            "measured_runs": len(total_lats),
            "latency_ms": {
                "runtime_only": rt_stats,
                "total_model": tot_stats,
            },
            "resources": {
                "peak_process_rss_mb": round(peak_rss / (1024 * 1024), 2),
                "process_cpu_mean_percent": round(float(np.mean(proc_cpu)), 2),
                "process_cpu_p95_percent": round(float(np.percentile(proc_cpu, 95)), 2),
                "system_cpu_mean_percent": round(float(np.mean(sys_cpu)), 2),
                "system_cpu_p95_percent": round(float(np.percentile(sys_cpu, 95)), 2),
                "temperature_start_c": temp_start,
                "temperature_end_c": temp_end,
                "arm_clock_start_mhz": clock_start,
                "arm_clock_end_mhz": clock_end,
                "throttling_start": throttle_start,
                "throttling_end": throttle_end,
            },
            "raw_csv": str(csv_path.relative_to(DEV_ROOT)) if csv_path.is_relative_to(DEV_ROOT) else str(csv_path),
        }
        repeat_rows.append(rep_row)
        print(
            f"  rep {rep}/{repeats}: runtime p50={rt_stats['p50']:.2f}ms (p95={rt_stats['p95']:.2f}), "
            f"total p50={tot_stats['p50']:.2f}ms (p95={tot_stats['p95']:.2f}), "
            f"temp={temp_start}->{temp_end}C, throttle={throttle_end.get('code')}, status={rep_row['status']}",
            flush=True,
        )

    rep_rt_p50 = [r["latency_ms"]["runtime_only"]["p50"] for r in repeat_rows]
    rep_tot_p50 = [r["latency_ms"]["total_model"]["p50"] for r in repeat_rows]

    summary = {
        "runtime_only": percentiles(all_runtime),
        "total_model": percentiles(all_total),
        "repeat_median_runtime_p50_ms": round(float(np.median(rep_rt_p50)), 3),
        "repeat_median_total_p50_ms": round(float(np.median(rep_tot_p50)), 3),
        "peak_process_rss_mb": max(r["resources"]["peak_process_rss_mb"] for r in repeat_rows),
        "process_cpu_mean_percent": round(
            float(np.mean([r["resources"]["process_cpu_mean_percent"] for r in repeat_rows])), 2
        ),
        "process_cpu_p95_percent": round(
            float(np.mean([r["resources"]["process_cpu_p95_percent"] for r in repeat_rows])), 2
        ),
        "system_cpu_mean_percent": round(
            float(np.mean([r["resources"]["system_cpu_mean_percent"] for r in repeat_rows])), 2
        ),
        "system_cpu_p95_percent": round(
            float(np.mean([r["resources"]["system_cpu_p95_percent"] for r in repeat_rows])), 2
        ),
        "temperature_start_c": repeat_rows[0]["resources"]["temperature_start_c"],
        "temperature_end_c": repeat_rows[-1]["resources"]["temperature_end_c"],
        "temperature_max_c": max(
            t
            for r in repeat_rows
            for t in (r["resources"]["temperature_start_c"], r["resources"]["temperature_end_c"])
            if t is not None
        ),
        "any_throttling_or_undervoltage": any(
            s.get("undervoltage_current")
            or s.get("throttled_current")
            or s.get("freq_capped_current")
            or s.get("undervoltage_since_boot")
            or s.get("throttled_since_boot")
            for r in repeat_rows
            for s in (r["resources"]["throttling_start"], r["resources"]["throttling_end"])
        ),
        "any_nan_or_inf": any_nonfinite,
        "output_shapes": [list(s) for s in sorted(observed_shapes)],
        "output_format": output_format,
    }

    result = {
        "id": spec["id"],
        "group": spec["group"],
        "role": spec["role"],
        "model": spec["model"],
        "variant": spec.get("variant", "phase_a_baseline"),
        "backend": spec["backend"],
        "precision": spec["precision"],
        "artifact_path": str(spec["path"].relative_to(REPO_ROOT)),
        "artifact_sha256": hashes,
        "model_size_bytes": size_bytes,
        "model_size_mb": round(size_bytes / (1024 * 1024), 3),
        "status": "valid" if all(r["status"] == "valid" for r in repeat_rows) else "invalid",
        "summary": summary,
        "repeats": repeat_rows,
    }
    (raw_dir / f"{spec['id']}.json").write_text(json.dumps(result, indent=2))
    return result


def build_comparisons(results_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    pairs = [
        (
            "yolo12n_onnx_fp32_320",
            "yolov12n_onnx_fp32_320_baseline",
            "yolov12n_onnx_fp32_320_improved_c1",
        ),
        (
            "yolo26n_onnx_int8_320",
            "yolov26n_onnx_int8_320_baseline",
            "yolov26n_onnx_int8_320_improved_kd_sat",
        ),
        (
            "yolo26n_ncnn_fp32_320",
            "yolov26n_ncnn_fp32_320_baseline",
            "yolov26n_ncnn_fp32_320_improved_kd_sat",
        ),
    ]
    for group, base_id, imp_id in pairs:
        if base_id not in results_by_id or imp_id not in results_by_id:
            continue
        base = results_by_id[base_id]
        imp = results_by_id[imp_id]
        base_rt_p50 = base["summary"]["runtime_only"]["p50"]
        imp_rt_p50 = imp["summary"]["runtime_only"]["p50"]
        base_tot_p50 = base["summary"]["total_model"]["p50"]
        imp_tot_p50 = imp["summary"]["total_model"]["p50"]

        rt_delta_ms = imp_rt_p50 - base_rt_p50
        rt_delta_pct = (rt_delta_ms / base_rt_p50) * 100.0 if base_rt_p50 else 0.0
        tot_delta_ms = imp_tot_p50 - base_tot_p50
        tot_delta_pct = (tot_delta_ms / base_tot_p50) * 100.0 if base_tot_p50 else 0.0
        size_delta_bytes = imp["model_size_bytes"] - base["model_size_bytes"]
        schema_match = (
            base["summary"]["output_shapes"] == imp["summary"]["output_shapes"]
            and base["summary"]["output_format"] == imp["summary"]["output_format"]
        )
        no_throttle = not (
            base["summary"]["any_throttling_or_undervoltage"]
            or imp["summary"]["any_throttling_or_undervoltage"]
        )
        no_nan = not (base["summary"]["any_nan_or_inf"] or imp["summary"]["any_nan_or_inf"])
        latency_gate_pass = tot_delta_pct <= 5.0

        comparisons[group] = {
            "baseline_id": base_id,
            "improved_id": imp_id,
            "runtime_p50_ms": {"baseline": base_rt_p50, "improved": imp_rt_p50, "delta_ms": round(rt_delta_ms, 3), "delta_pct": round(rt_delta_pct, 2)},
            "total_p50_ms": {"baseline": base_tot_p50, "improved": imp_tot_p50, "delta_ms": round(tot_delta_ms, 3), "delta_pct": round(tot_delta_pct, 2)},
            "total_p95_ms": {"baseline": base["summary"]["total_model"]["p95"], "improved": imp["summary"]["total_model"]["p95"]},
            "peak_rss_mb": {"baseline": base["summary"]["peak_process_rss_mb"], "improved": imp["summary"]["peak_process_rss_mb"]},
            "model_size_bytes": {"baseline": base["model_size_bytes"], "improved": imp["model_size_bytes"], "delta_bytes": size_delta_bytes},
            "gates": {
                "latency_p50_increase_le_5pct": latency_gate_pass,
                "no_throttling_or_undervoltage": no_throttle,
                "no_nan_or_inf": no_nan,
                "output_schema_preserved": schema_match,
                "all_passed": all([latency_gate_pass, no_throttle, no_nan, schema_match]),
            },
        }

    return comparisons


def main():
    parser = argparse.ArgumentParser(description="Phase B Pi 4B Benchmark (Section 15)")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--input-size", type=int, default=320)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", nargs="*", help="Optional subset of artifact IDs")
    parser.add_argument(
        "--merge-from-raw",
        action="store_true",
        help="Merge existing per-artifact JSON files from --raw-dir into --output-json after running",
    )
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Failed to read benchmark image: {args.image}")

    specs = ARTIFACT_SPECS
    if args.only:
        allowed = set(args.only)
        specs = [s for s in specs if s["id"] in allowed]
        if not specs:
            raise ValueError(f"No matching artifact specs for: {args.only}")

    started_at = datetime.now(timezone.utc).isoformat()
    results_by_id: dict[str, dict[str, Any]] = {}
    for spec in specs:
        res = benchmark_artifact(
            spec=spec,
            image=image,
            warmup=args.warmup,
            runs=args.runs,
            repeats=args.repeats,
            input_size=args.input_size,
            threads=args.threads,
            raw_dir=args.raw_dir,
        )
        results_by_id[spec["id"]] = res

    if args.merge_from_raw:
        for spec in ARTIFACT_SPECS:
            raw_json = args.raw_dir / f"{spec['id']}.json"
            if raw_json.is_file() and spec["id"] not in results_by_id:
                results_by_id[spec["id"]] = json.loads(raw_json.read_text())
        ordered = {}
        for spec in ARTIFACT_SPECS:
            if spec["id"] in results_by_id:
                ordered[spec["id"]] = results_by_id[spec["id"]]
        results_by_id = ordered

    report = {
        "schema_version": "phase_b_pi_benchmark_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "started_at": started_at,
        "reference_plan": "ke_hoach_trien_khai_KD_vs_Safety_Aware.md__.md (Section 15)",
        "environment": {
            "device_model": get_device_model(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_governor": get_cpu_governor(),
            "arm_clock_mhz": get_arm_clock_mhz(),
            "onnxruntime_version": ort.__version__,
            "ncnn_version": getattr(ncnn, "__version__", "unknown"),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "psutil_version": psutil.__version__,
            "benchmark_image": str(args.image.relative_to(REPO_ROOT)),
            "benchmark_image_shape": list(image.shape),
            "initial_throttle_state": get_throttle_state(),
            "initial_temperature_c": get_temperature_c(),
        },
        "protocol": {
            "input_size": args.input_size,
            "batch": 1,
            "threads": args.threads,
            "warmup": args.warmup,
            "runs_per_repeat": args.runs,
            "repeats": args.repeats,
            "render": False,
            "image_decode": "outside_timer",
            "timing_scope": "runtime_only_and_total_model_preprocess_inference_postprocess_excluding_image_decode",
        },
        "artifacts": results_by_id,
        "comparisons": build_comparisons(results_by_id),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved comparison report to: {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
