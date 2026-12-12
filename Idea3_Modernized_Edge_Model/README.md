# Idea 3 — Modernized & Compressed Edge Model ("E2L-Next")

**Project:** An Improved Edge-Cloud Collaborative Framework for Real-Time UAV Object Detection
**Base paper:** Y. Yuan et al., "Edge-Cloud Collaborative UAV Object Detection: Edge-Embedded Lightweight Algorithm Design and Task Offloading Using Fuzzy Neural Network," IEEE Trans. Cloud Comput., vol. 12, no. 1, pp. 306-318, 2024. DOI: 10.1109/TCC.2024.3361858

## What this contribution does

The base paper's edge model (E2L = MobileNet + YOLOv4, 12.69M params) reaches only 13.2 FPS on a Jetson Xavier NX and is built from 2016-2020 era components. It also applies **no modern deployment optimization** and is evaluated on **PASCAL VOC** (not a UAV dataset).

Our contribution (Idea 3) fixes all of this:

1. **Modernize** — rebuild the edge detector on a modern nano-architecture (YOLOv8n / YOLOv11n, MobileNetV3) while keeping the paper's spirit: **SE attention blocks**, CIoU loss, DIOU-style NMS.
2. **Compress / Deploy** — apply **INT8 quantization** and **TensorRT compilation** (FP16 & INT8 engines) for the target GPU.
3. **Evaluate properly** — train and test on a real UAV dataset (**VisDrone2019**), reporting params, FLOPs, mAP, FPS, and latency across FP32 / FP16 / INT8.

**Target:** >30 FPS (true real-time) with equal-or-better mAP than the original E2L / YOLOv4-tiny baselines.

## Folder structure

```
Idea3_Modernized_Edge_Model/
├── README.md            # this file
├── PLAN.md              # step-by-step implementation plan (phases 0-6)
├── requirements.txt     # Python dependencies
├── configs/             # training / benchmark configuration files
├── data/                # datasets (VisDrone) — downloaded, not in git
│   └── visdrone/
├── src/                 # source code
│   ├── datasets/        # download_visdrone.py (HF, YOLO-format) + official-zip converter
│   ├── models/          # se_yolo.py — E2L-Next builder (nano-YOLO + SE attention)
│   ├── train.py         # training entry point
│   ├── export.py        # ONNX / TensorRT export + INT8 calibration
│   └── benchmark.py     # FPS / latency / memory benchmarks
├── runs/                # training outputs, exported engines, benchmark logs
└── docs/                # results tables, plots, report notes
```

## Environment

- OS: Windows 11
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)
- Python: 3.14 (see PLAN.md Phase 0 — PyTorch version pinned accordingly)
- Frameworks: PyTorch, Ultralytics (YOLOv8/11), ONNX, TensorRT, OpenCV

## Status

- [x] Project structure created
- [x] Phase 0: environment setup — FULLY DONE (torch 2.14.1+cu130 on RTX 4050 ✅, ultralytics, TensorRT 11.4, ONNX Runtime GPU; NVIDIA driver updated 552.22 → 621.14)
- [x] Phase 1: dataset preparation — FULLY DONE (VisDrone2019: 17,258 files, train 6,471 / val 548 / test-dev 1,610; nc=10; sanity checks + stats in `docs/dataset_stats.md`; 20 verified samples in `docs/dataset_samples/`)
- [ ] Phase 2: baselines trained (yolo8n, yolo11n) — smoke test (2 epochs) running first
- [ ] Phase 3: our SE-enhanced modern model trained (code ready: `src/models/se_yolo.py`)
- [ ] Phase 4: export + quantization (ONNX / TensorRT / INT8) — code ready: `src/export.py`
- [ ] Phase 5: benchmark & comparison — code ready: `src/benchmark.py`
- [ ] Phase 6: report & results write-up
