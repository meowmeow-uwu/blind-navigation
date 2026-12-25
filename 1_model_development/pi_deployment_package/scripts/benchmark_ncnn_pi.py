import argparse
import time, json, statistics
from pathlib import Path

import cv2
import ncnn
import numpy as np
import psutil

parser = argparse.ArgumentParser(description="NCNN inference-only Pi benchmark")
parser.add_argument("--model", default="yolov8n")
parser.add_argument("--weights-dir", type=Path, default=Path("weights/ncnn"))
parser.add_argument("--image", type=Path, default=Path("assets/sample_rod.jpg"))
parser.add_argument("--output", type=Path)
parser.add_argument("--size", type=int, default=320)
parser.add_argument("--warmup", type=int, default=30)
parser.add_argument("--runs", type=int, default=300)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--threads", type=int, default=4)
args = parser.parse_args()

MODEL_DIR = args.weights_dir / f"{args.model}_ncnn_fp32"
PARAM = MODEL_DIR / "model.ncnn.param"
BIN = MODEL_DIR / "model.ncnn.bin"
IMAGE = args.image
OUT = args.output or Path(f"benchmarks_pi/{args.model}_ncnn_fp32_{args.size}")
SIZE, WARMUP, RUNS, REPEATS = args.size, args.warmup, args.runs, args.repeats

net = ncnn.Net()
net.opt.num_threads = args.threads
net.opt.use_vulkan_compute = False
assert net.load_param(str(PARAM)) == 0
assert net.load_model(str(BIN)) == 0

img = cv2.imread(str(IMAGE))
assert img is not None

def prepare():
    mat = ncnn.Mat.from_pixels_resize(
        img,
        ncnn.Mat.PixelType.PIXEL_BGR2RGB,
        img.shape[1], img.shape[0],
        SIZE, SIZE,
    )
    mat.substract_mean_normalize(
        [0.0, 0.0, 0.0],
        [1 / 255.0, 1 / 255.0, 1 / 255.0],
    )
    return mat

input_mat = prepare()

def infer():
    ex = net.create_extractor()
    ex.input("in0", input_mat)
    ret, output = ex.extract("out0")
    if ret != 0:
        raise RuntimeError(f"NCNN extract failed: {ret}")
    arr = np.asarray(output)
    if not np.isfinite(arr).all():
        raise RuntimeError("NCNN output contains NaN/Inf")

for _ in range(WARMUP):
    infer()

results = []
for repeat in range(REPEATS):
    samples = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        infer()
        samples.append((time.perf_counter_ns() - start) / 1e6)

    samples.sort()
    row = {
        "repeat": repeat + 1,
        "p50_ms": statistics.median(samples),
        "p95_ms": samples[int(0.95 * (len(samples) - 1))],
        "p99_ms": samples[int(0.99 * (len(samples) - 1))],
        "mean_ms": statistics.mean(samples),
    }
    results.append(row)
    print(
        f"Rep {repeat + 1}: p50={row['p50_ms']:.3f} ms, "
        f"p95={row['p95_ms']:.3f} ms"
    )

report = {
    "model": f"{args.model}_ncnn_fp32_{SIZE}",
    "timing_scope": "ncnn_inference_only",
    "input_size": SIZE,
    "threads": args.threads,
    "warmup": WARMUP,
    "runs": RUNS,
    "repeats": REPEATS,
    "peak_process_rss_mb": psutil.Process().memory_info().rss / 1024**2,
    "results": results,
}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "benchmark_results.json").write_text(
    json.dumps(report, indent=2)
)
