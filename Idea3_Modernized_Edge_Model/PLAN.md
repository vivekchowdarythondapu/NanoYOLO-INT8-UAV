# Implementation Plan — Idea 3: Modernized & Compressed Edge Model (E2L-Next)

Goal: build, compress, and benchmark a modern lightweight edge detector for UAV object
detection that beats the base paper's E2L (12.69M params, 13.2 FPS, VOC evaluation)
in both speed and accuracy, evaluated on a real UAV dataset (VisDrone).

---

## Phase 0 — Environment setup (once, on this machine)

- [ ] 0.1 Verify Python + pip (Python 3.14 detected; check PyTorch wheel availability for 3.14,
      if unavailable install Python 3.12 via `winget install Python.Python.3.12` and create a venv).
- [ ] 0.2 Create virtual environment: `python -m venv venv` inside this folder; activate it.
- [ ] 0.3 Install dependencies from `requirements.txt` (torch/torchvision CUDA build,
      ultralytics, opencv-python, onnx, onnxruntime-gpu, pycocotools, matplotlib, pandas).
- [ ] 0.4 Verify GPU: `python -c "import torch; print(torch.cuda.is_available())"` → True (RTX 4050).
- [ ] 0.5 (Optional, for full TensorRT path) Install TensorRT Windows package + `pip install tensorrt`
      or `pip install nvidia-tensorrt`; if not feasible, fall back to ONNXRuntime-INT8 +
      PyTorch quantization for the compression results.

Deliverable: working venv where `python src/train.py --help` runs.

## Phase 1 — Dataset preparation (VisDrone2019)

- [~] 1.1 Download VisDrone2019-DET (train 6,471 / val 548 / test-dev 1,610 images).
      **Source used:** HuggingFace `banu4prasad/VisDrone-Dataset` — already converted to
      Ultralytics YOLO format (images/ + labels/ pairs), license CC-BY-NC-SA-3.0.
      Script: `src/datasets/download_visdrone.py` (resumable, threaded).
- [x] 1.2 Annotation conversion — **NOT needed** for this source (pre-converted).
      `src/datasets/convert_visdrone.py` is kept only as fallback for the official
      annotation zip (vision.ict.ac.cn).
- [x] 1.3 `data/visdrone/visdrone.yaml` — auto-written by the downloader after scanning
      labels (class count determined empirically from label files).
- [ ] 1.4 Sanity checks: visualize 20 random images with boxes; count class histogram
      (expect heavy imbalance: car/pedestrian dominate — classes kept as-is from the
      pre-converted source; document the exact class count used in the report).

Deliverable: YOLO-format dataset in `data/visdrone/` + working dataloader.

## Phase 2 — Baselines (so we have something to beat)

- [ ] 2.1 `YOLOv4-tiny` baseline (the paper used it at the edge) — implement or port
      (if porting is too costly, use reported paper numbers + a well-known implementation, document).
- [ ] 2.2 `YOLOv8n` pretrained (COCO) fine-tuned on VisDrone — ultralytics, 100-150 epochs,
      imgsz 640, batch to fit 6GB VRAM.
- [ ] 2.3 `YOLO11n` fine-tuned the same way (newer nano family).
- [ ] 2.4 Record for each: params, FLOPs, mAP@0.5, mAP@0.5:0.95, FPS (FP32, this laptop GPU).

Deliverable: `docs/baselines.md` table.

## Phase 3 — OUR model: "E2L-Next" (modern + SE attention)

- [ ] 3.1 Architecture decision (document in `docs/design.md`):
      - Option A (twist on ultralytics): YOLOv8n with **SE blocks inserted** after the
        backbone C2f stages (channel attention = paper's key idea), trained from scratch/fine-tuned.
      - Option B (lighter twist): YOLOv8n + MobileNetV3-small backbone transfer.
      Choose A unless VRAM/time forces B.
- [ ] 3.2 Implement SE insertion (`src/models/se_yolo.py` — `nn.Module` wrapper or YAML model
      variant using ultralytics' `nn.SeModule`-style blocks).
- [ ] 3.3 Verify CIoU + DIoU-NMS: confirm ultralytics uses CIoU-style bbox loss; enable
      DIoU-NMS at inference if supported (else note as difference from paper).
- [ ] 3.4 Train E2L-Next same protocol as baselines (same epochs/seed/imgsz for fair comparison).
- [ ] 3.5 Ablation: YOLOv8n vs YOLOv8n+SE — isolate the SE contribution.

Deliverable: trained `runs/` weights + `docs/e2l_next.md`.

## Phase 4 — Compression: export & quantization

- [ ] 4.1 Export best model → ONNX (`ultralytics.export`), verify ONNX output == PyTorch output
      (max abs diff threshold 1e-4) on 10 sample images.
- [ ] 4.2 FP16: TensorRT FP16 engine (or ONNXRuntime FP16 fallback) — measure accuracy drop.
- [ ] 4.3 INT8: calibration with ~200-500 VisDrone images:
      - path 1: TensorRT INT8 with calibration cache (best),
      - path 2 fallback: ONNX Runtime dynamic/static INT8 quantization,
      - path 3 fallback: PyTorch static quantization (FBGEMM on x86 — note: not Jetson-representative).
- [ ] 4.4 Accuracy gate: if INT8 mAP drop > 1.5 pts vs FP32 → redo calibration or
      consider quantization-aware training (QAT) — document decision.

Deliverable: `runs/export/` engines + `docs/compression.md` (size, accuracy per precision).

## Phase 5 — Benchmark & comparison (the money table)

- [ ] 5.1 Latency benchmark: 200+ warm-up runs, report mean/p50/p95 per model × precision
      (PyTorch FP32, TensorRT FP16, TensorRT INT8) — `src/benchmark.py`.
- [ ] 5.2 Throughput: FPS = 1/mean latency; also real video loop FPS (30-frame VisDrone video).
- [ ] 5.3 Memory: model file size, VRAM used (torch.cuda.max_memory_allocated).
- [ ] 5.4 Comparison table: E2L (paper numbers), YOLOv4-tiny, YOLOv8n, YOLO11n,
      E2L-Next FP32, E2L-Next FP16, E2L-Next INT8 — columns: params, mAP50, mAP50-95, FPS, size MB.
- [ ] 5.5 Plots: mAP-vs-FPS scatter (Pareto), precision-vs-latency bar chart.
- [ ] 5.6 Edge-device honesty note: all FPS measured on RTX 4050 laptop; add a conversion note
      (or use `deep-learning-perf` style estimates) for Jetson-class devices; if a Jetson is
      available in the lab, re-run benchmark there (Phase 5 stretch goal).

Deliverable: `docs/results.md` + plots for the report/presentation.

## Phase 6 — Report & deliverables

- [ ] 6.1 Contribution paragraph update in the proposal ("what we built + key numbers").
- [ ] 6.2 Results section: tables + figures + discussion of INT8 accuracy trade-off.
- [ ] 6.3 Limitations (no real Jetson, dataset class imbalance, calibration set size).
- [ ] 6.4 Slides / demo: one video inference GIF (edge-style) + the Pareto plot.

---

## Risks & fallbacks

| Risk | Fallback |
|---|---|
| Python 3.14 unsupported by PyTorch | Install Python 3.12, create dedicated venv |
| TensorRT install painful on Windows | ONNXRuntime (+onnxruntime-gpu) FP16/INT8 quantization; still valid compression results |
| 6GB VRAM limits batch size | imgsz 640, batch 8-16, gradient accumulation, mosaic augmentation on |
| VisDrone download slow/blocked | Try UAVDT (smaller) as primary, VisDrone as secondary |
| E2L reproduction too costly | Use paper's reported E2L numbers (12.69M/13.2 FPS/VOC mAP) as reference row + YOLOv4-tiny as re-trained edge baseline |

## Fairness rules (for credibility)

- Same dataset, imgsz, epochs, augmentation, seed for all models we train.
- Report both mAP@0.5 and mAP@0.5:0.95.
- Report measured numbers only from our runs; numbers quoted from the paper are labeled "reported by paper".
- INT8 results always paired with the calibration method used.
