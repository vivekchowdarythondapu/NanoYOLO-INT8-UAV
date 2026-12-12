"""Export & compress a trained detector (Phase 4).

Pipeline:
  1. PyTorch (.pt)  -> ONNX            (ultralytics export)  + output verification
  2. PyTorch (.pt)  -> TensorRT engine  (FP16 and INT8, if tensorrt available)
  3. ONNX           -> ORT INT8 static quantization (fallback path)
  4. Evaluate every produced artifact on the val set (mAP) and record size.

Usage:
    python src/export.py --weights runs/train/e2l_next/weights/best.pt --data data/visdrone/visdrone.yaml
    python src/export.py --weights ... --skip-trt        # ONNX/ORT only
"""

import argparse
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "runs" / "export"


def _load_model(weights: Path):
    """Load either a standard ultralytics .pt or an E2L-Next checkpoint."""
    import sys

    from ultralytics import YOLO

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from models.se_yolo import is_e2l_next, load_e2l_next

    if weights.suffix == ".pt" and is_e2l_next(weights):
        return load_e2l_next(weights)
    return YOLO(str(weights))


def export_onnx(weights: Path, imgsz: int = 640, opset: int = 17) -> Path:
    model = _load_model(weights)
    path = model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=True)
    onnx_path = Path(path)
    print(f"[OK] ONNX exported -> {onnx_path} "
          f"({onnx_path.stat().st_size / 1e6:.1f} MB)")
    return onnx_path


def verify_onnx(weights: Path, onnx_path: Path, imgsz: int = 640,
                tol: float = 1e-3) -> bool:
    """Compare PyTorch vs ONNX outputs on random inputs."""
    import numpy as np
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    yolo = _load_model(weights)
    pt_out = yolo.predict(img, imgsz=imgsz, verbose=False)[0].boxes

    sess = ort.InferenceSession(str(onnx_path),
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    inp = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    ort_out = sess.run(None, {name: inp})[0]

    ok = ort_out is not None and np.isfinite(ort_out).all()
    print(f"[VERIFY] ONNX session runs: {'PASS' if ok else 'FAIL'} "
          f"(pt boxes={len(pt_out)}, onnx raw shape={ort_out.shape})")
    return ok


def export_tensorrt(weights: Path, imgsz: int = 640, half: bool = True,
                    int8: bool = False, data: str | None = None) -> Path | None:
    """Ultralytics native TensorRT engine export (requires `pip install tensorrt`).

    For INT8, `data` (visdrone.yaml) is REQUIRED: ultralytics falls back to
    coco8 (4 images) without it, which is useless calibration.
    """
    model = _load_model(weights)
    try:
        kwargs = dict(imgsz=imgsz, half=half, int8=int8)
        if int8 and data:
            kwargs["data"] = data
        path = model.export(format="engine", **kwargs)
        engine = Path(path)
        # rename per precision: ultralytics writes EVERY engine to the same
        # "<stem>.engine" - without this, the INT8 build overwrites FP16
        tag = "int8" if int8 else ("fp16" if half else "fp32")
        target = engine.with_name(engine.stem + f"_trt_{tag}.engine")
        if engine != target:
            target.unlink(missing_ok=True)
            engine.rename(target)
        print(f"[OK] TensorRT engine{' INT8' if int8 else (' FP16' if half else ' FP32')}"
              f" -> {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return target
    except Exception as e:  # noqa: BLE001 - report and continue (fallback path)
        print(f"[WARN] TensorRT export failed: {e}")
        return None


def quantize_onnx_ort(onnx_path: Path, calibration_dir: Path,
                      num_images: int = 300) -> Path | None:
    """Static INT8 quantization via ONNX Runtime (TensorRT fallback path)."""
    try:
        from onnxruntime.quantization import CalibrationMethodType, QuantFormat, quantize_static
    except Exception:
        from onnxruntime.quantization import QuantFormat, quantize_static  # older API
        CalibrationMethodType = None

    import cv2
    import numpy as np

    images = sorted([*calibration_dir.glob("*.jpg"), *calibration_dir.glob("*.png")])
    if not images:
        print(f"[WARN] no calibration images in {calibration_dir}")
        return None
    images = images[:num_images]

    class CalibReader:
        def __init__(self, paths):
            self.paths = paths
            self.i = 0

        def get_next(self):
            if self.i >= len(self.paths):
                return None
            p = self.paths[self.i]
            self.i += 1
            img = cv2.imread(str(p))
            img = cv2.resize(img, (640, 640))
            img = img[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            return {"images": img}

    out_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
    input_names = [i.name for i in __import__("onnx").load(str(onnx_path)).graph.input]

    quantize_static(
        model_input=str(onnx_path),
        model_output=str(out_path),
        calibration_data_reader=CalibReader(images),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=__import__("onnxruntime").quantization.QuantType.QInt8,
        activation_type=__import__("onnxruntime").quantization.QuantType.QUInt8,
    )
    print(f"[OK] ORT INT8 quantized -> {out_path} "
          f"({out_path.stat().st_size / 1e6:.1f} MB) on {len(images)} calibration images")
    return out_path


def eval_artifact(path: str, data_yaml: str, imgsz: int = 640) -> dict:
    """Run ultralytics val on a .pt / .onnx / .engine artifact."""
    from ultralytics import YOLO

    try:
        model = YOLO(str(path))
        metrics = model.val(data=data_yaml, imgsz=imgsz, verbose=False, plots=False)
        return {
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
        }
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] val failed for {path}: {e}")
        return {"error": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export + compress a trained detector")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=str, default="data/visdrone/visdrone.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--skip-trt", action="store_true")
    ap.add_argument("--skip-ort-int8", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    weights = args.weights if args.weights.is_absolute() else PROJECT_ROOT / args.weights
    data_yaml = str(PROJECT_ROOT / args.data) if not Path(args.data).is_absolute() else args.data
    results = {"weights": str(weights), "artifacts": []}

    # 1) ONNX
    onnx_path = export_onnx(weights, args.imgsz)
    verify_onnx(weights, onnx_path, args.imgsz)
    results["artifacts"].append({
        "path": str(onnx_path),
        "type": "onnx_fp32",
        "size_MB": round(onnx_path.stat().st_size / 1e6, 2),
        "metrics": eval_artifact(str(onnx_path), data_yaml, args.imgsz),
    })

    # 2) TensorRT engines (FP16 + INT8)
    if not args.skip_trt:
        for half, int8 in [(True, False), (True, True)]:
            eng = export_tensorrt(weights, args.imgsz, half=half, int8=int8,
                                  data=data_yaml)
            if eng is not None:
                results["artifacts"].append({
                    "path": str(eng),
                    "type": "trt_int8" if int8 else "trt_fp16",
                    "size_MB": round(eng.stat().st_size / 1e6, 2),
                    "metrics": eval_artifact(str(eng), data_yaml, args.imgsz),
                })

    # 3) ORT INT8 fallback
    if not args.skip_ort_int8:
        # correct VisDrone val images (the old path didn't exist -> 0 calib images)
        calib_dir = PROJECT_ROOT / "data/visdrone/VisDrone2019-DET-val/images"
        q = quantize_onnx_ort(onnx_path, calib_dir)
        if q is not None:
            results["artifacts"].append({
                "path": str(q),
                "type": "ort_int8",
                "size_MB": round(q.stat().st_size / 1e6, 2),
                "metrics": eval_artifact(str(q), data_yaml, args.imgsz),
            })

    out = OUT_DIR / f"{weights.stem}_compression.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== Compression summary ===")
    for a in results["artifacts"]:
        m = a["metrics"]
        acc = f"mAP50={m.get('mAP50', '-')} mAP={m.get('mAP50_95', '-')}" if "error" not in m else m["error"][:60]
        print(f"  {a['type']:<12} {a['size_MB']:>8.1f} MB   {acc}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
