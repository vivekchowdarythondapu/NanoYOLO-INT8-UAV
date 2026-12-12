# E2L-Next — Mentor Briefing (Team 12)

> Presentation: 11 Nov 2026 · Status: **✅ ALL PHASES COMPLETE** (all 4
> trainings 150/150, all exports + benchmarks measured; citations deferred)

---

## 1. Introduction (6 points — simple English)

1. **Problem.** Drones (UAVs) capture small, dense objects — people, cars,
   bicycles — in aerial images. Detectors must run on small edge hardware, so
   models must be **small and fast**, not just accurate.
2. **Dataset.** We use **VisDrone2019-DET**: 8,629 training images,
   548 validation images (38,759 objects), 10 classes, very small objects.
3. **Base paper.** The E2L paper (12.69M params, 13.2 FPS on Jetson) showed
   that adding **SE (Squeeze-and-Excitation) channel attention** to a detector
   helps on drone imagery.
4. **Our idea (contribution 1 — modernize).** We transplant the paper's SE
   block onto a **modern nano detector** (YOLOv8n / YOLO11n) → we call it
   **E2L-Next**. Fair comparison: same 150 epochs, same seed, same data.
5. **Our idea (contribution 2 — compress).** We compress E2L-Next with
   **TensorRT FP16 and INT8** and measure size / speed / accuracy loss —
   the deployment story for edge devices.
6. **Honest finding.** SE alone did **not** improve accuracy on VisDrone
   (see table) — a valid ablation result. The **compression results are the
   headline contribution**.

---

## 2. Related Work (3–4 methods)

| # | Method | What it is | How we use it |
|---|--------|-----------|---------------|
| 1 | **YOLOv8n** (Ultralytics, 2023) | Modern nano single-stage detector | Baseline 1 |
| 2 | **YOLO11n** (Ultralytics, 2024) | Successor of YOLOv8, C3k2 blocks | Baseline 2 |
| 3 | **E2L (base paper)** | MobileNet+YOLOv4 + SE attention, 12.69M params | Source of our SE idea |
| 4 | **TensorRT INT8 quantization** (NVIDIA) | FP32 → INT8 with calibration | Our compression tool |

*(15 citations to be inserted — deferred per mentor instruction.)*

---

## 3. Method — What is E2L-Next?

SE block (paper Eqs. 1–3, reduction ratio r=4):

- **Squeeze:** average-pool each channel → one number per channel (Eq. 1)
- **Excitation:** tiny MLP learns which channels matter → sigmoid weights
  (Eq. 2)
- **Reweight:** multiply channels by those weights (Eq. 3)

We insert SE after the backbone stages of YOLOv8n/YOLO11n.
Cost: **+0.19M parameters** (3.01M → 3.20M).

**Why?** SE tells the network "which feature channels to pay attention to"
— exactly what a paper claimed helps on drone images.

---

## 4. Experimental Setup (fair protocol)

- 150 epochs, image size 640, batch 16, **seed 0**, patience 30
- Same VisDrone data splits for every model
- All models start from **COCO-pretrained** weights
- Hardware: RTX 4050 Laptop GPU (6 GB), Windows 11, Python 3.14, PyTorch 2.14

---

## 5. Results

### 5.1 Accuracy (Phase 3 — COMPLETE, all 150 epochs)

| Model | best mAP50 | epoch | best mAP50-95 | final mAP50 | params |
|---|---|---|---|---|---|
| YOLOv8n (baseline 1) | **0.3445** | 127 | **0.1904** | 0.3421 | 3.01M |
| YOLO11n (baseline 2) | 0.3379 | 120 | 0.1882 | 0.3336 | 2.59M |
| **E2L-Next = v8n + SE (ours)** | 0.3191 | 139 | 0.1778 | 0.3185 | 3.20M |
| **E2L-Next = v11n + SE (ours)** | 0.3222 | 139 | 0.1794 | 0.3217 | 2.78M |

**Reading — the ablation, both backbones (this is the strong version):**

| Backbone | without SE | with SE | SE effect |
|---|---|---|---|
| YOLOv8n | 0.3445 | 0.3191 | **−2.54** points |
| YOLO11n | 0.3379 | 0.3222 | **−1.57** points |

SE **hurt on both backbones** (replicated result, not a one-off): the SE
trick from the base paper does **not** transfer as a free win to a modern
backbone on this dense small-object dataset. (Both SE models land at ~0.32 —
remarkably consistent.)

### 5.2 Compression (Phase 4 — COMPLETE, all evaluated on the 548-image val set)

| Artifact | Size | mAP50 | mAP50-95 | Δ mAP50 vs .pt |
|---|---|---|---|---|
| PyTorch FP32 (.pt) | 6.0 MB | 0.3191 | 0.1778 | — (reference) |
| ONNX FP32 | 12.3 MB | 0.3106 | 0.1757 | −0.0085 |
| TensorRT FP16 | 53.6 MB | 0.3101 | 0.1753 | −0.0090 |
| **TensorRT INT8** (548-img calibration) | 42.7 MB | **0.2963** | 0.1661 | **−0.0228** |
| ONNX INT8 dynamic (alt path) | 3.4 MB | 0.3017 | 0.1681 | −0.0174 (accuracy fine, but slow — see §5.3) |
| ONNX INT8 static (attempt) | 3.5 MB | 0.0000 | 0.0000 | ❌ failed attempt — reported honestly (static QDQ collapsed the head; dynamic path used instead) |

**Reading:** INT8 costs only **~1.4 mAP50 points** vs ONNX FP32 — normal
quantization cost, this is the deployable edge model. Note: TensorRT engine
files embed compiled GPU kernels (TRT 11 compiler backend), so *file* size is
larger than the raw weights — the weight precision itself is 4× smaller
(INT8 vs FP32). The compact-size story is ONNX INT8 (3.4 MB, 3.6× smaller
than ONNX FP32).

### 5.3 Speed (Phase 5 — COMPLETE, idle GPU, 200 runs, warmup 30, imgsz 640)

End-to-end = full predict path (preprocess + inference + NMS), unless marked *raw*.

| Model / artifact | Precision | mean ms | p95 ms | FPS | size |
|---|---|---|---|---|---|
| YOLOv8n .pt | FP32 | 13.36 | 22.96 | 74.8 | 6.51 MB |
| YOLOv8n .pt | FP16 | 15.36 | 27.80 | 65.1 | 6.51 MB |
| YOLO11n .pt | FP32 | 15.23 | 28.25 | 65.7 | 5.51 MB |
| YOLO11n .pt | FP16 | 15.81 | 24.27 | 63.3 | 5.51 MB |
| E2L-Next v11n+SE .pt | FP32 | 19.09 | 33.87 | 52.4 | 5.47 MB |
| E2L-Next v11n+SE .pt | FP16 | 17.25 | 25.17 | 58.0 | 5.47 MB |
| E2L-Next .pt | FP32 | 13.14 | 20.45 | 76.1 | 6.25 MB |
| E2L-Next .pt | FP16 | 12.12 | 18.47 | 82.5 | 6.25 MB |
| E2L-Next ONNX *raw* | FP32 | 6.01 | 8.96 | 166.5 | 12.27 MB |
| E2L-Next ONNX e2e | FP32 | 7.85 | 12.03 | 127.5 | 12.27 MB |
| E2L-Next ONNX INT8-dyn *raw* | INT8 | 627.9 | 657.2 | 1.6 ⚠️ | 3.36 MB |
| **E2L-Next TensorRT FP16** e2e | FP16 | 5.05 | 6.66 | **198.2** | 53.65 MB |
| **E2L-Next TensorRT INT8** e2e | INT8 | 4.70 | 5.79 | **212.9** | 42.67 MB |

**Headline:** TensorRT INT8 = **212.9 FPS, 2.8× faster than PyTorch FP32**
(76.1 FPS) while keeping mAP50 = 0.2963 (−2.3 pts vs .pt reference).
For reference, the base E2L paper ran at **13.2 FPS on Jetson** — we report
FPS on RTX 4050 (not directly comparable, stated in the report).

**Honest notes for Q&A:**
- ONNX INT8 *dynamic* has good accuracy (mAP50 0.3017) and tiny size (3.4 MB)
  but runs at 1.6 FPS: ONNX Runtime executes dynamic-quant ops on CPU only —
  a runtime limitation, not a model problem. TensorRT INT8 is the fast path.
- ONNX Runtime CUDA EP confirmed active (`CUDAExecutionProvider` first in
  session providers) — ONNX numbers are real GPU numbers.
- Nano models sometimes run FP16 *slower* than FP32 (v8n/v11n above): kernel
  launch overhead dominates at this size; E2L-Next's FP16 does speed up.

---

### 5.4 Master comparison — reference paper vs. ours (PLAN.md §5.4)

| | **E2L (paper)** | **YOLOv4-tiny** (planned baseline, not trained — paper row used instead) | **YOLOv8n** | **YOLO11n** | **E2L-Next FP32** | **E2L-Next FP16** | **E2L-Next INT8** |
|---|---|---|---|---|---|---|---|
| params | 12.69 M | — | 3.01 M | 2.59 M | 3.20 M | 3.20 M | 3.20 M (weights ~3.2 MB) |
| mAP50 | VOC — not comparable | — | 0.3445 | 0.3379 | 0.3191 (.pt) / 0.3106 (ONNX) | 0.3101 | **0.2963** (TRT) / 0.3017 (ONNX-dyn) |
| mAP50-95 | not reported | — | 0.1904 | 0.1882 | 0.1778 | 0.1753 | 0.1661 |
| FPS | **13.2** (Jetson Xavier NX) | — | 76.1 | 65.7 | 76.1 (.pt) / 127.5 (ONNX e2e) | **198.2** | **212.9** |
| size MB | ~50.8 (est. params×4) | — | 6.51 | 5.51 | 6.25 (.pt) / 12.27 (ONNX) | 53.65 (engine) | 42.67 (engine) / **3.36 (ONNX)** |
| eval data | PASCAL VOC (20 cls, ground) | — | VisDrone | VisDrone | VisDrone | VisDrone | VisDrone |
| deployment opts | none | — | — | — | — | TensorRT | TensorRT INT8 + ONNX |

**Honest caveats (state these in the report):**
- Paper FPS is on **Jetson Xavier NX**, ours on **RTX 4050 Laptop** — not a
  same-device race; we report both and note the hardware.
- Paper accuracy is on **PASCAL VOC**, ours on **VisDrone** — mAP columns are
  NOT comparable across that boundary (this is gap L10 of our study: the paper
  never measures mAP on a UAV dataset).
- Paper's precise E2L mAP is not stated in our study notes ("minimal mAP loss
  vs YOLOv4" only) → shown as "not reported" rather than invented.
- Our clear wins that ARE comparable: **4× fewer params**, **real-time (>30
  FPS) reached**, **modern dataset protocol**, **first compression results
  (FP16/INT8)**.

## 6. Discussion / Take-aways

1. **Compression works** (headline): ONNX INT8 = 3.4 MB (3.6× smaller than
   FP32 ONNX), TensorRT INT8 = **212.9 FPS (2.8× speedup)** for −2.3 mAP50 —
   this is what a drone can actually carry.
2. **SE is not a free lunch** (replicated on 2 backbones): transplanting an
   attention block from an old architecture to a modern one *hurts* —
   −2.54 mAP50 on v8n, −1.57 on v11n — modern backbones already learn
   channel weighting. (Good discussion point for Q&A.)
3. **Fairness protocol** (fixed seed, fixed epochs, COCO init) makes every
   number above directly comparable.

## 7. Future Work

- INT8 calibration debug (ORT path), PTQ vs QAT
- Longer training / larger input for SE variants
- Jetson deployment test (paper reports 13.2 FPS — we compare to RTX 4050)

---

### ✅ Morning checklist (11 Nov) — DONE except citations

- [x] TensorRT FP16 + INT8 export numbers → §5.2 (0.3101 / 0.2963 mAP50)
- [x] Phase 5 benchmark rows → §5.3 (TRT INT8 = 212.9 FPS headline)
- [x] ORT INT8 dynamic val → §5.2 (0.3017 mAP50, 3.4 MB)
- [x] YOLO11n+SE training completes → §5.1 (0.3222 mAP50, ep139)
- [x] Benchmark YOLO11n+SE → §5.3 (52.4 / 58.0 FPS FP32/FP16)
- [x] 4-model table + paper comparison §5.4
- [ ] Fill 15 citations (deferred per mentor)
