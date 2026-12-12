"""Benchmark inference latency / FPS / model size (Phase 5).

Measures end-to-end single-image inference latency for:
  - PyTorch FP32  (.pt)
  - PyTorch FP16  (.pt, half on GPU)
  - ONNX Runtime FP32 / FP16 (.onnx)   [TensorRT engine hook added in Phase 4]

Usage:
    python src/benchmark.py --weights runs/train/yolo8n/weights/best.pt --imgsz 640 --runs 200
    python src/benchmark.py --onnx runs/export/yolo8n.onnx --imgsz 640 --runs 200
    python src/benchmark.py --all            # benchmark everything found in runs/

Outputs: console table + JSON lines appended to runs/benchmark/results.jsonl
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "runs" / "benchmark"


def timeit(fn, warmup: int, runs: int) -> list[float]:
    """Return list of per-run latencies (seconds)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def summarize(name: str, times: list[float], extra: dict | None = None) -> dict:
    times_ms = [t * 1000 for t in times]
    stats = {
        "name": name,
        "mean_ms": round(statistics.fmean(times_ms), 3),
        "p50_ms": round(statistics.median(times_ms), 3),
        "p95_ms": round(sorted(times_ms)[int(0.95 * len(times_ms)) - 1], 3),
        "fps": round(1.0 / statistics.fmean(times), 2),
        "runs": len(times_ms),
    }
    if extra:
        stats.update(extra)
    return stats


def _load_model(weights: Path):
    """Load either a standard ultralytics .pt or an E2L-Next checkpoint."""
    from ultralytics import YOLO

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from models.se_yolo import is_e2l_next, load_e2l_next

    if weights.suffix == ".pt" and is_e2l_next(weights):
        return load_e2l_next(weights)
    return YOLO(str(weights))


def bench_pytorch(weights: Path, imgsz: int, warmup: int, runs: int,
                   half: bool = False, device: str = "cuda") -> dict:
    import torch

    model = _load_model(weights)
    dev = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    model.model.to(dev)

    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    do_half = half and dev == "cuda"

    def infer():
        if do_half:
            model.predict(dummy, imgsz=imgsz, device=dev, half=True, verbose=False)
        else:
            model.predict(dummy, imgsz=imgsz, device=dev, verbose=False)

    times = timeit(infer, warmup, runs)
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    prec = "FP16" if do_half else "FP32"
    return summarize(f"{weights.name}[{prec}]", times,
                     {"params_M": round(params, 2), "size_MB": round(weights.stat().st_size / 1e6, 2)})


def bench_onnx(onnx_path: Path, imgsz: int, warmup: int, runs: int,
               fp16: bool = False) -> dict:
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = sess.get_inputs()[0].name
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float16 if fp16 else np.float32)

    def infer():
        sess.run(None, {input_name: dummy})

    times = timeit(infer, warmup, runs)
    prec = "FP16" if fp16 else "FP32"
    return summarize(f"{onnx_path.name}[ONNX-{prec}]", times,
                     {"size_MB": round(onnx_path.stat().st_size / 1e6, 2)})


def bench_artifact(path: Path, imgsz: int, warmup: int, runs: int) -> dict:
    """Benchmark ANY ultralytics-loadable artifact (.pt/.onnx/.engine).

    Uses the unified ultralytics predict path, so TensorRT engines are timed
    end-to-end exactly like the PyTorch baseline (same pre/post-processing).
    """
    from ultralytics import YOLO

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    model = YOLO(str(path))
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    def infer():
        model.predict(dummy, imgsz=imgsz, verbose=False)

    times = timeit(infer, warmup, runs)
    return summarize(f"{path.name}[infer]", times,
                     {"size_MB": round(path.stat().st_size / 1e6, 2)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Latency/FPS benchmark")
    ap.add_argument("--weights", type=Path, default=None, help=".pt weights to bench")
    ap.add_argument("--onnx", type=Path, default=None, help=".onnx model to bench")
    ap.add_argument("--artifact", type=Path, default=None,
                    help="any .pt/.onnx/.engine benchmarked via ultralytics predict")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    if args.weights:
        results.append(bench_pytorch(args.weights, args.imgsz, args.warmup, args.runs,
                                     half=False, device="cpu" if args.cpu else "cuda"))
        if not args.cpu:
            results.append(bench_pytorch(args.weights, args.imgsz, args.warmup, args.runs,
                                         half=True, device="cuda"))
    if args.onnx:
        results.append(bench_onnx(args.onnx, args.imgsz, args.warmup, args.runs, fp16=False))
    if args.artifact:
        results.append(bench_artifact(args.artifact, args.imgsz, args.warmup, args.runs))

    if not results:
        print("Nothing to benchmark. Pass --weights and/or --onnx "
              "(or implement --all when runs/ has models).")
        return

    # print table
    hdr = f"{'model':<34} {'mean ms':>9} {'p50 ms':>8} {'p95 ms':>8} {'FPS':>7} {'MB':>7}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['name']:<34} {r['mean_ms']:>9} {r['p50_ms']:>8} "
              f"{r['p95_ms']:>8} {r['fps']:>7} {r.get('size_MB', '-'):>7}")

    out = OUT_DIR / "results.jsonl"
    with open(out, "a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
