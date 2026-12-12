# NanoYOLO-INT8-UAV

**Real-time UAV object detection, compressed for the edge — 212.9 FPS with 93% of accuracy retained.**

A complete, reproducible **train → export → quantize → compile → benchmark** pipeline that takes a
nano-YOLO detector trained on drone footage and pushes it through ONNX and TensorRT (FP16 / INT8)
to run at video rate on a single GPU.

| | |
|---|---|
| ⚡ **Speed** | **212.9 FPS** (4.70 ms/image) with TensorRT INT8 — **2.8×** the FP32 checkpoint (76.1 FPS) |
| 🎯 **Accuracy kept** | **93%** of mAP50 (0.2963 vs 0.3191 reference) |
| 📦 **Smallest artifact** | **3.36 MB** (ONNX INT8, 3.6× smaller than the 12.27 MB FP32 export) |
| 📊 **Real-time bar** | ~7× above the 30 FPS required for smooth video |
| 🔬 **Honesty** | 2 failure modes measured, root-caused, and reported — not hidden |

---

## The problem

On a drone, an accurate detector is too heavy for on-board compute, and streaming every frame to the
cloud burns bandwidth and adds wireless delay. This project studies the **edge side** of that
trade-off: how far can a modern lightweight detector be pushed toward real time when it is
compressed and deployed properly?

## What the pipeline does

```
VisDrone2019 ──► train 4 configs ──► PyTorch .pt ──► ONNX (opset 17) ──► TensorRT FP16
 (one fixed                                                            │
  protocol)                                                            └──► TensorRT INT8
                                                                                  ▲
                                                              calibration on all 548
                                                              validation images
                          every artifact ──► re-evaluated on the same val split
                                       └──► benchmarked end-to-end (30 warm-up + 200 timed runs)
```

---

## Results

### 1. Training accuracy (150 epochs, identical protocol for all four)

| Model | mAP50 | mAP50–95 | Best epoch | Params |
|---|---|---|---|---|
| YOLOv8n (baseline) | **0.3445** | **0.1901** | 127 | 3.14 M |
| YOLO11n (baseline) | 0.3379 | 0.1882 | 120 | 2.61 M |
| E2L-Next (v8) | 0.3191 | 0.1778 | 139 | 3.01 M |
| E2L-Next (v11) | 0.3222 | 0.1794 | 139 | 2.59 M |

> E2L-Next narrows the detection head (80 → 64 channels): **smaller, not more accurate** — the
> accuracy cost is reported exactly as measured.

### 2. Compression: size vs. accuracy (every artifact re-evaluated on the same 548-image split)

| Artifact | Size | mAP50 | Δ |
|---|---|---|---|
| PyTorch .pt (reference) | 6.25 MB | 0.3191 | — |
| ONNX FP32 | 12.27 MB | 0.3106 | −0.9 |
| TensorRT FP16 | 53.65 MB* | 0.3101 | −0.9 |
| **TensorRT INT8** | 42.67 MB* | **0.2963** | **−2.3 (keeps 93%)** |
| ONNX INT8 (dynamic) | **3.36 MB** | 0.3017 | −1.7 |
| ONNX INT8 (static) | 3.46 MB | **0.0000** | **failed** |

\* engine files embed NVIDIA-compiled GPU kernels; the weights themselves are FP16/INT8.

### 3. End-to-end speed (single RTX 4050, batch 1, 640×640, 30 warm-up + 200 timed runs)

| Configuration | Precision | Latency | FPS |
|---|---|---|---|
| YOLOv8n .pt | FP32 | 13.36 ms | 74.8 |
| YOLO11n .pt | FP32 | 15.23 ms | 65.7 |
| E2L-Next (v8) .pt | FP32 | 13.14 ms | 76.1 |
| E2L-Next (v11) .pt | FP32 | 19.09 ms | 52.4 |
| ONNX (end-to-end) | FP32 | 7.85 ms | 127.5 |
| TensorRT | FP16 | 5.05 ms | 198.2 |
| **TensorRT** | **INT8** | **4.70 ms** | **212.9** |
| ONNX INT8 (dynamic) | INT8 | 612.6 ms | 1.6 |

## Two honest failure modes

A quantization pipeline that can fail silently is a real risk — so both failures are kept in the
tables and root-caused here:

1. **Static ONNX INT8 collapsed to 0.0000 mAP50.** The calibration produced activation ranges that
   destroyed the detection head. Reported, not deleted.
2. **Dynamic ONNX INT8 runs at 1.6 FPS.** Accuracy is fine (0.3017), but ONNX Runtime falls back to
   **CPU** for the quantized operators — an 8-bit model became the slowest configuration measured.
   This is exactly why the working path is **TensorRT INT8 on the GPU**.

---

## Dataset — VisDrone2019-DET

Drone imagery, **10 classes** (pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor).

| Split | Images | Objects |
|---|---|---|
| train | 6,471 | 343,205 |
| val | 548 | 38,759 |
| test-dev | 1,610 | 75,102 |

The dataset is **not included** in this repo (subject to VisDrone's terms) — use the provided
scripts to download and convert it.

## Training protocol (identical for all four models — architecture is the only variable)

150 epochs · 640×640 · batch 16 · seed 0 · workers 4 · early-stopping patience 30 ·
COCO-pretrained initialization — configured in [`Idea3_Modernized_Edge_Model/configs/train.yaml`](Idea3_Modernized_Edge_Model/configs/train.yaml).

---

## Repository structure

```
.
├── Idea3_Modernized_Edge_Model/
│   ├── configs/train.yaml          # fixed training protocol (150 ep, 640, batch 16, seed 0)
│   ├── data/visdrone/visdrone.yaml # dataset config (images downloaded separately)
│   ├── src/
│   │   ├── train.py                # training entry point
│   │   ├── export.py               # ONNX export + TensorRT FP16/INT8 + INT8 calibration
│   │   ├── benchmark.py            # end-to-end FPS / latency benchmark
│   │   ├── models/se_yolo.py       # E2L-Next builder (nano-YOLO + SE attention)
│   │   └── datasets/               # download / convert / sanity-check VisDrone
│   ├── runs/                       # training & benchmark logs (results.csv, *.json, *.jsonl)
│   ├── docs/                       # notes and briefings
│   ├── README.md                   # detailed project README
│   └── requirements.txt
└── README.md                       # this file
```

## Getting started

```powershell
# 1. environment
cd Idea3_Modernized_Edge_Model
pip install -r requirements.txt

# 2. dataset (downloads VisDrone2019 and writes visdrone.yaml)
python src/datasets/download_visdrone.py
python src/datasets/convert_visdrone.py --src <raw-visdrone-root> --dst data/visdrone
python src/datasets/sanity_check.py

# 3. train (one model, or drop --model to train the list in configs/train.yaml)
python src/train.py --config configs/train.yaml --model yolov8n.pt

# 4. export + compress: .pt -> ONNX (opset 17) -> TensorRT FP16/INT8 (calibrated on the 548 val images)
python src/export.py --weights runs/train/<run>/weights/best.pt --data data/visdrone/visdrone.yaml

# 5. benchmark end-to-end (30 warm-up + 200 timed runs)
python src/benchmark.py --weights runs/train/<run>/weights/best.pt
python src/benchmark.py --artifact runs/export/best_trt_int8.engine --warmup 30 --runs 200
```

Every table above is rebuilt from the raw logs in `runs/` (`results.csv`, `best_compression.json`,
`ort_int8_val.json`, `results.jsonl`) — no hand-typed numbers.

## Environment (measured on)

- **GPU:** NVIDIA RTX 4050 Laptop, 6 GB · **OS:** Windows 11
- **Python** 3.14 · **PyTorch** 2.14.1 + CUDA 13.0 · **Ultralytics** 8.4.203
- **ONNX** 1.23.2 / **ONNX Runtime** 1.31.1 · **TensorRT** 11.4

> ⚠️ All FPS numbers come from **this one GPU**. Cross-device comparisons (e.g. embedded Jetson
> boards) or cross-dataset mAP comparisons are not apples-to-apples and are not made in this repo.

---

## Team

**Team 12** — Department of CSE, SRM University AP:
Vivek Chowdary Thondapu · Lakshmi Sai Abhinav Tommandru · Hashith Alakunta ·
Madhava Narasimha Sai Kalyan Aravapalli · Syam Venkata Sai Ram Kolli · Deepak Reddy Avuthu
