#!/bin/bash
set -e
echo "PBL6 Raspberry Pi Deployment Runner"
pip install -r requirements-pi.txt --quiet
python scripts/collect_environment.py
python scripts/smoke_test_deployment.py --model-dir weights
python scripts/benchmark_pi.py --onnx-dir weights/onnx --output benchmarks_pi --imgsz 320 640
echo "Pi benchmark complete. Upload benchmarks_pi/ to repo."
