"""Benchmark thực tế trên Raspberry Pi 4B (chạy song song khi YOLO đang hoạt động)."""
import argparse
import os
import subprocess
import time
import numpy as np
import onnxruntime as ort


def read_pi_telemetry():
    info = {}
    for key, cmd in [
        ("temp", ["vcgencmd", "measure_temp"]),
        ("throttled", ["vcgencmd", "get_throttled"]),
    ]:
        try:
            info[key] = subprocess.check_output(cmd, text=True).strip()
        except Exception:
            info[key] = "N/A"
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--model", default="msrlstm_fall_50hz.onnx")
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    model_path = os.path.join(args.dir, args.model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = np.random.randn(1, 150, 3).astype(np.float32)

    print("Before:", read_pi_telemetry())
    for _ in range(30):
        sess.run(None, {inp_name: x})

    lats = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        lats.append((time.perf_counter() - t0) * 1000.0)

    print(f"Model      : {args.model} ({os.path.getsize(model_path)/1024:.1f} KB)")
    print(f"Threads    : {args.threads} | Runs: {args.runs}")
    print(f"Latency ms : p50={np.percentile(lats, 50):.2f} | p95={np.percentile(lats, 95):.2f} | p99={np.percentile(lats, 99):.2f}")
    print("After :", read_pi_telemetry())


if __name__ == "__main__":
    main()
