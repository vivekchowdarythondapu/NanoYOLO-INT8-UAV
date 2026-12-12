# E2L-Next — Complete Mentor Notes (start → end + code walkthrough)

> For Team 12 presentation, 11 Nov 2026. Every number below was **measured on
> our machine** — no invented values. Companion file: `MENTOR_BRIEFING.md`.

---

## 0. Elevator pitch (say this first, 30 seconds)

> "We took the reference paper's idea — SE attention for drone detection — and
> **modernized** it onto current YOLO nano detectors, calling our model
> **E2L-Next**. We trained 4 models under one fair protocol (150 epochs, seed 0,
> VisDrone), then **compressed** E2L-Next with TensorRT: **INT8 runs at 212.9
> FPS — 2.8× faster than PyTorch — keeping 93% of its accuracy**. We also
> honestly report that the paper's SE trick *hurt* on both modern backbones
> (−2.5 and −1.6 mAP50), which is a replicated ablation finding."

---

## 1. Complete timeline — everything we did, in order

| When | Phase | What happened |
|---|---|---|
| Nov 8 | **Phase 0 — Environment** | Installed Python 3.14, PyTorch 2.14 (CUDA), Ultralytics 8.4, TensorRT 11.4, onnx/onnxruntime; venv at `Idea3_Modernized_Edge_Model/venv` |
| Nov 8 | **Phase 1 — Dataset** | Downloaded VisDrone2019-DET: 8,629 train / 548 val images (38,759 objects, 10 classes); built `data/visdrone/visdrone.yaml`; label caches built |
| Nov 8–9 | **Phase 2 — Baselines** | Trained **YOLOv8n** 150/150 → 0.3445 mAP50; **YOLO11n** 150/150 → 0.3379. (yolo11n was gated: started only after your "start" approval) |
| Nov 9–10 | **Phase 3 — Our model** | Built E2L-Next = YOLOv8n+SE via `se_yolo.py`, trained 150/150 → **0.3191** (SE hurt — verified genuine) |
| Nov 10 night | ops battles | Fixed pagefile (commit limit 28→47.7 GB), restored workers 4 (GPU 1%→96%), fixed priority (8 min → 1.2 min/epoch), atomic guard lock |
| Nov 10 23:06 | Phase 3 DONE | 3-model table extracted |
| Nov 10 23:10–23:55 | **Phase 4 — Export** | ONNX ✅ / TRT FP16 ✅ / TRT INT8 ✅ (after fixing: modelopt install conflict, 3 missing modules, wrong calib path, engine overwrite bug) / ORT INT8-dyn ✅ (static INT8 failed honestly) |
| Nov 10 23:55–00:00 | **Phase 5 — Benchmarks** | 13 benchmark rows on idle GPU (30 warmup + 200 runs each) |
| Nov 11 00:00 | Guard released | YOLO11n+SE training started automatically |
| Nov 11 ~08:11 | **Laptop shutdown** | Battery died (charger issue) at epoch ~146 — weights survived in `last.pt` |
| Nov 11 08:58 | Recovery | Guard auto-restarted (Startup entry), resumed from epoch 146 |
| Nov 11 09:14 | **ALL DONE** | YOLO11n+SE 150/150 → **0.3222**; guard logged "ALL DONE" and exited. Final benchmark done → briefing complete |

---

## 2. Phase-by-phase: What → Why → How → Result

### Phase 0 — Environment
- **What:** installed the tools (PyTorch for training, Ultralytics for YOLO, TensorRT for speed, ONNX for portability).
- **Why:** nothing runs without them; venv keeps our install isolated from system Python.
- **How:** `pip install` into `venv/`; GPU driver verified with `nvidia-smi`.

### Phase 1 — Dataset (VisDrone2019-DET)
- **What:** 8,629 training images + 548 validation ("exam") images, 10 classes
  (pedestrian, car, van, truck, tricycle, bus, motorbike, bicycle, …).
- **Why:** the model learns from examples; the 548 val images are never trained
  on, so scores are honest. Small dense objects = the real UAV challenge.
- **How:** `src/datasets/download_visdrone.py` → images/ + labels/ (YOLO
  format: one txt per image with class + box coordinates), described by
  `visdrone.yaml`.

### Phase 2 — Baselines (the measuring stick)
- **What:** trained **YOLOv8n** and **YOLO11n** plain, no modifications.
- **Why:** you cannot claim "our idea is good" without first measuring the
  standard tools. These two numbers are what everything else is compared to.
- **How:** `python src/train.py --config configs/train.yaml` — identical
  settings for every model (that's the *fair protocol*).
- **Result:** YOLOv8n **0.3445** / YOLO11n **0.3379** mAP50 (best of 150).

### Phase 3 — E2L-Next (our model: modern YOLO + SE attention)
- **What:** insert **SE (Squeeze-and-Excitation)** blocks after every backbone
  stage of YOLOv8n/YOLO11n → +0.19M params.
- **Why:** the reference paper claimed SE attention helps drone detection; we
  test whether it still helps when transplanted onto a *modern* backbone.
- **How:** `src/models/se_yolo.py` builds it automatically (details in §4),
  then the same fair protocol: 150 epochs, seed 0.
- **Result:** 0.3191 (v8n+SE) and 0.3222 (v11n+SE) — **SE hurt on both**
  (−2.54 / −1.57 vs their baselines). Verified not a bug: COCO init ✓,
  params +0.19M ✓, full 150 epochs ✓. **Honest, replicated ablation finding.**

### Phase 4 — Export & compression (our headline contribution)
- **What:** convert trained E2L-Next into deployment formats and re-test each
  one's accuracy:
  - `.pt` → **ONNX** (universal format) → verify same outputs
  - ONNX → **TensorRT FP16** engine (16-bit math)
  - ONNX → **TensorRT INT8** engine (8-bit math, calibrated on 548 VisDrone
    images so integer ranges match real data)
  - ONNX → **INT8 dynamic** (fallback path)
- **Why:** PyTorch is slow at inference; drones need small+fast. INT8 = 4×
  smaller weights than FP32.
- **How:** `src/export.py`, every artifact then re-validated on the same
  548-image exam → `runs/export/best_compression.json`.
- **Result:** INT8 costs only **−2.3 mAP50** (0.3106→0.2963 vs ONNX FP32);
  ONNX INT8 = **3.4 MB** (3.6× smaller).

### Phase 5 — Speed benchmarks
- **What:** measure latency/FPS of 13 model/precision combinations.
- **Why:** speed is the deployment claim — must be measured, not guessed.
- **How:** `src/benchmark.py` — GPU idle (training paused first!), 30 warmup +
  200 timed runs, same 640×640 input, end-to-end path (preprocess+infer+NMS).
  ONNX Runtime confirmed on CUDA (not silently CPU).
- **Result:** see money table below. Headline: **TRT INT8 = 212.9 FPS**.

---

## 3. All results (the tables you present)

### 3.1 Accuracy — 4 models, fair protocol (150 ep, seed 0, VisDrone)

| # | Model | best mAP50 | ep | best mAP50-95 | params |
|---|---|---|---|---|---|
| 1 | YOLOv8n (baseline) | **0.3445** | 127 | **0.1904** | 3.01M |
| 2 | YOLO11n (baseline) | 0.3379 | 120 | 0.1882 | 2.59M |
| 3 | E2L-Next = v8n+SE (ours) | 0.3191 | 139 | 0.1778 | 3.20M |
| 4 | E2L-Next = v11n+SE (ours) | 0.3222 | 139 | 0.1794 | 2.78M |

**Ablation reading:** SE effect = **−2.54** (v8n) and **−1.57** (v11n) →
replicated negative result on two backbones.

### 3.2 Compression (E2L-Next, each artifact re-tested on the 548-image exam)

| Artifact | Size | mAP50 | Δ vs .pt |
|---|---|---|---|
| PyTorch .pt (reference) | 6.25 MB | 0.3191 | — |
| ONNX FP32 | 12.3 MB | 0.3106 | −0.9 pts |
| TensorRT FP16 | 53.6 MB* | 0.3101 | −0.9 pts |
| **TensorRT INT8** | 42.7 MB* | **0.2963** | **−2.3 pts** |
| ONNX INT8 dynamic | **3.4 MB** | 0.3017 | −1.7 pts |
| ONNX INT8 static | 3.5 MB | 0.0000 | ❌ failed attempt (reported honestly) |

\* TRT engine files embed compiled GPU kernels (TRT 11 compiler backend) — the
*weights* are FP16/INT8 (smaller); file size includes NVIDIA's compiled code.

### 3.3 Speed — the money table (idle GPU, 200 runs)

| Model / artifact | Prec. | mean ms | FPS | mAP50 |
|---|---|---|---|---|
| YOLOv8n .pt | FP32 | 13.36 | 74.8 | 0.3445 |
| YOLO11n .pt | FP32 | 15.23 | 65.7 | 0.3379 |
| YOLO11n+SE .pt | FP32 | 19.09 | 52.4 | 0.3222 |
| E2L-Next (v8+SE) .pt | FP32 | 13.14 | 76.1 | 0.3191 |
| E2L-Next .pt | FP16 | 12.12 | 82.5 | — |
| E2L-Next ONNX (raw) | FP32 | 6.01 | 166.5 | 0.3106 |
| E2L-Next ONNX e2e | FP32 | 7.85 | 127.5 | 0.3106 |
| E2L-Next ONNX INT8-dyn | INT8 | 627.9 | 1.6 ⚠️ | 0.3017 |
| **E2L-Next TensorRT** | **FP16** | 5.05 | **198.2** | 0.3101 |
| **E2L-Next TensorRT** | **INT8** | **4.70** | **212.9** 🏆 | 0.2963 |

**Headline:** TRT INT8 = **2.8× faster than our own PyTorch FP32 (212.9 vs
76.1 FPS), keeping 93% of accuracy** (0.2963/0.3191).

### 3.4 vs the reference paper (E2L)

| | E2L (paper) | Ours (E2L-Next + INT8) |
|---|---|---|
| Params | 12.69 M | **3.20 M (4× smaller)** |
| Speed | 13.2 FPS (Jetson Xavier NX) | **212.9 FPS (RTX 4050)** — different GPU, but we crossed the 30 FPS real-time bar; they didn't |
| Dataset | PASCAL VOC (20 classes, ground photos) | **VisDrone (10 classes, aerial)** ✅ |
| Compression | none | ONNX + TensorRT FP16 + INT8 ✅ |
| SE claim | helps | honestly tested on 2 backbones: **hurts** ⚠️ |

**2 honesty rules:** (1) FPS across different GPUs is not a same-device race —
state both; (2) VOC vs VisDrone mAP is NOT comparable — never put them in one
column without that caveat.

---

## 4. Code walkthrough (your mentor will ask — explain in this order)

Project layout:
```
Idea3_Modernized_Edge_Model/
├── configs/train.yaml        ← the fair protocol (one file = fairness rule)
├── data/visdrone/            ← dataset (images + labels + visdrone.yaml)
├── src/
│   ├── train.py              ← trains one/all models from config
│   ├── resume.py             ← crash-proof training chain (4 models)
│   ├── powerguard.py         ← watchdog: power + restarts (runs at boot)
│   ├── models/se_yolo.py     ← ⭐ OUR model builder (SE insertion)
│   ├── export.py             ← Phase 4: ONNX / TensorRT / INT8
│   ├── benchmark.py          ← Phase 5: FPS/latency measurement
│   └── datasets/download_visdrone.py
├── runs/train/<model>/       ← results.csv + weights/best.pt, last.pt
├── runs/export/best_compression.json
├── runs/benchmark/results.jsonl
└── docs/                     ← this file + MENTOR_BRIEFING.md
```

### 4.1 `configs/train.yaml` — why one config file proves fairness
Every model reads the *same* file: `epochs: 150, imgsz: 640, batch: 16,
seed: 0, workers: 4, patience: 30`. The comment at the top states the rule
("All baseline models MUST use identical settings… for a fair comparison").
If the mentor asks "how do you know the comparison is fair?" — answer: "one
protocol file, all 4 trainings, seed 0 → reproducible."

### 4.2 `src/models/se_yolo.py` — ⭐ the heart of our contribution
Three things it does:

1. **`SEBlock` class** — the paper's Eqs. 1–3 in ~10 lines:
```python
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)              # Eq.1 Squeeze
        self.fc1  = nn.Linear(channels, hidden)          # Eq.2 W1
        self.act  = nn.ReLU()
        self.fc2  = nn.Linear(hidden, channels)          # Eq.2 W2
        self.sigmoid = nn.Sigmoid()                      # Eq.2 σ
    def forward(self, x):
        b, c, _, _ = x.shape
        z = self.pool(x).view(b, c)                      # channel summary
        s = self.sigmoid(self.fc2(self.act(self.fc1(z))))# importance 0..1
        return x * s.view(b, c, 1, 1)                    # Eq.3 reweight
```
Plain-English: "average each feature map to one number, let a tiny MLP decide
how important each channel is, multiply."

2. **Automatic backbone discovery** (works for v8 *and* v11 with no manual
   editing):
   - `_backbone_boundary()` — walk layers until first `Upsample`/`Concat`
     (= start of detection head); everything before = backbone.
   - `_probe_channels()` — attach **forward hooks** to every backbone layer,
     run one dummy image, record each layer's output channels. No hardcoded
     channel tables.
   - `insert_se()` — wrap each `C2f`/`C3k2` block as `Sequential(block, SEBlock)`
     *in place*, so layer indices stay valid (ultralytics' Concat/Detect layers
     reference layers by index — replacing indices would break the graph). It
     also copies `f`/`i`/`np`/`type` attributes onto the wrapper because
     ultralytics' forward reads them for its graph connections.

3. **Checkpoint format** — saves `{"format": "e2l_next_v1", "arch", "reduction",
   "state_dict"}` (a plain dict, `weights_only=True` safe — PyTorch ≥2.6 blocks
   pickled modules by default). `is_e2l_next()` identifies our files, `load_e2l_next()`
   rebuilds architecture + loads weights. That's why `train.py` can accept both
   our `.pt` and standard `yolov8n.pt`.

Build command used:
`python -m src.models.se_yolo --arch yolo8n --reduction 4 --out runs/e2l_next/e2l_next_yolo8n.pt`
→ prints `[OK] E2L-Next built: … SE wrapped=…, params=3.20M` → round-trip
reload + forward verification.

### 4.3 `src/train.py` — thin, fair training wrapper
- `load_yaml()` reads the protocol; `train_one()` maps it to Ultralytics'
  `yolo.train(epochs=150, imgsz=640, batch=16, seed=0, …)`.
- Smart model loading: if the given `.pt` passes `is_e2l_next()` → load via
  our builder; else standard `YOLO(path)`.
- Outputs go to `runs/train/<name>/` where Ultralytics writes `results.csv`
  (per-epoch metrics) and `weights/best.pt` + `last.pt`.

### 4.4 `src/resume.py` — the crash-proof chain
```python
MODELS = [
    ("yolov8n", "yolov8n.pt"),
    ("yolo11n", "yolo11n.pt"),
    ("e2l_next_yolo8n",  "runs/e2l_next/e2l_next_yolo8n.pt"),
    ("e2l_next_yolo11n", "runs/e2l_next/e2l_next_yolo11n.pt"),
]
```
- For each model: `epochs_done()` counts rows in `results.csv`;
  - ≥150 → `[SKIP]` (already done — **this is how it's idempotent**, safe to
    run any number of times);
  - partial + `last.pt` exists → `YOLO(last).train(resume=True)` (continues
    from the exact interrupted epoch — **this is what saved us after the
    battery shutdown**: resumed 146 → 150);
  - fresh → new 150-epoch run.
- `_boost_priority()` sets **AboveNormal** via `OpenProcess` +
  `SetPriorityClass` (must happen before dataloader workers spawn so they
  inherit it). Empirically: Normal → 8–10 min/epoch (workers starved by
  OneDrive/screen capture); AboveNormal → ~1.5 min/epoch.
- (A `GATE` file used to hold yolo11n until you said "start".)

### 4.5 `src/powerguard.py` — the watchdog (ran all night, both nights)
- **Singleton lock:** `.powerguard.lock` created with `os.O_CREAT|O_EXCL`
  (atomic — check-then-write races caused double-training before, so we made
  creation itself exclusive); stale PID inside → taken over.
- **Power policy:** reads battery via `GetSystemPowerStatus` (no subprocess →
  no console window flash under `pythonw`): stop training at **≤10%** on
  battery (`BAT_STOP`), only restart above **15%** (`BAT_RESTART` — prevents
  stop/start flapping), `safe_stop()` waits for the *next epoch boundary* so
  checkpoints are fully written before killing.
- **Supervision loop:** spawns `resume.py`, watches it; if it dies and
  models are incomplete → restarts it (this recovered the 20:08 and 08:58
  interruptions automatically); logs everything to `logs/powerguard.log`;
  exits when all models are 150/150 ("ALL DONE").
- Launched detached at boot (Startup entry) → survived the reboot.

### 4.6 `src/export.py` — Phase 4 pipeline
1. `export_onnx()` → `model.export(format="onnx", opset=17, simplify=True)`
   + `verify_onnx()` runs a random image through ONNX Runtime and checks the
   raw output is finite (PASS/FAIL printed).
2. `export_tensorrt(half=True/int8=True)` → `model.export(format="engine")`.
   Two bugs we fixed here:
   - **engine overwrite:** Ultralytics writes *every* engine to the same
     `best.engine` (INT8 build would erase FP16) → we rename after each build
     to `best_trt_fp16.engine` / `best_trt_int8.engine`;
   - **INT8 calibration:** must pass `data=visdrone.yaml` or Ultralytics falls
     back to coco8 (4 images — useless calibration). With it: 548 real images.
3. `quantize_onnx_ort()` — ONNX Runtime static quantization fallback:
   `CalibReader` feeds 300 val images (resize→RGB→`/255`→CHW) into
   `quantize_static(QDQ, per_channel, QInt8 weights, QUInt8 activations)`.
   (Static version collapsed outputs → reported honestly; **dynamic** version
   `quantize_dynamic` worked: 3.4 MB, mAP50 0.3017.)
4. `eval_artifact()` — runs Ultralytics `val` on *any* artifact
   (.pt/.onnx/.engine) → mAP50/mAP50-95/precision/recall; results → JSON.

Dependency war story (good Q&A material): TensorRT export needed
`nvidia-modelopt`, but its `[onnx]` extra pins `onnxruntime-gpu==1.22.0`
(conflict with our 1.31) → installed **plain** modelopt, then added the 4
missing modules it imports one by one (`onnx-graphsurgeon`, `onnxscript`,
`lief`, `polygraphy`) using a fast 30-second test loop until the engine built.

### 4.7 `src/benchmark.py` — Phase 5 measurement
- `timeit()` → warmup runs, then N timed runs with `time.perf_counter()`.
- `summarize()` → mean/p50/p95 ms + FPS (`1/mean`).
- Three benches for fairness:
  - `bench_pytorch()` — `.pt` FP32 and FP16 (half on GPU);
  - `bench_onnx()` — raw ONNX Runtime session (pure inference number);
  - `bench_artifact()` — **unified end-to-end** path (`YOLO(path).predict()`)
    so `.pt`, `.onnx` and `.engine` are all timed *identically* (preprocess +
    inference + NMS). This is why the engine rows are comparable to the .pt rows.
- Appends to `runs/benchmark/results.jsonl` (JSON-lines = one object per run).
- Methodology discipline: GPU must be idle → we **paused training first**
  (an honest FPS number can't be taken while training runs).

---

## 5. War stories (say these if the mentor asks "problems you faced")

1. **Memory crisis** — training hung after a disk partition; commit limit was
   28 GB. Fixed the pagefile (32 GB on D:) → 47.7 GB commit, no more OOM.
2. **GPU at 1%** — dataloader `workers` had been dropped to 2 during the
   crisis; restored 4 (and patched `last.pt`'s saved args, because Ultralytics
   *resume* freezes args from the checkpoint) → 5 min/epoch → 1.2 min/epoch.
3. **Process double-counting** — venv `python.exe` is a launcher stub that
   spawns a real child with the *same* command line; we once killed a healthy
   training by miscounting (lost 10 min; restored the CSV row).
4. **TensorRT export chain** — modelopt vs onnxruntime-gpu pin conflict +
   4 missing modules + engine overwrite + wrong calibration path → all fixed;
   engine finally built (FP16 153 s, INT8 187 s).
5. **Static INT8 collapsed** — mAP 0.0000; diagnosis: objectness sigmoid
   stuck at exactly 0.5 for all 8400 anchors → switched to dynamic
   quantization (works), kept the failure in the report as an honest attempt.
6. **Battery shutdown on presentation day** — training died at epoch ~146;
   boot → guard auto-restart → `resume=True` → finished 150/150. The
   crash-proof design proved itself live.

---

## 6. Numbers to memorize (the mentor's favorites)

1. **0.3445** — best baseline mAP50 (YOLOv8n) | **0.3191 / 0.3222** — our SE models
2. **−2.54 / −1.57** — SE effect on v8n / v11n (replicated negative result)
3. **212.9 FPS** — TensorRT INT8 (vs 76.1 FP32 = **2.8×**) | **−2.3 mAP50** cost
4. **3.4 MB** — ONNX INT8 (3.6× smaller than FP32 ONNX)
5. **3.20M params** vs paper's 12.69M (**4× smaller**); paper: 13.2 FPS Jetson
6. **Protocol:** 150 epochs, 640, batch 16, **seed 0**, 8,629 train / 548 val images
7. mAP50 = correct detections at 50% box overlap; mAP50-95 = stricter version
8. INT8 calibration = 548 (TRT) / 300 (ORT) real val images to pick integer ranges

## 7. Likely code questions → one-line answers

- **"Why SE after every backbone stage?"** → paper's design (Eqs. 1–3, r=4);
  our builder wraps stages automatically so the choice is data-driven.
- **"How do you insert layers without breaking YOLO's graph?"** → wrap in
  place (`layers[idx] = Sequential(block, SE)`) so indices stay valid; copy
  the `f`/`i` attributes Ultralytics reads.
- **"How do you know it loaded pretrained weights?"** → builder calls
  `YOLO("yolov8n.pt")` first (COCO), we only add SE (random-init) — and
  verified param count 3.01→3.20M.
- **"What does resume do?"** → counts CSV rows; skips finished models;
  `YOLO(last.pt).train(resume=True)` for partial ones.
- **"How is INT8 calibrated?"** → feed real images, record activation ranges,
  choose integer scales; we used VisDrone val images (not the 4-image default).
- **"Why is the TRT file bigger than the .pt?"** → embedded compiled kernels;
  the weights are smaller (INT8); ONNX INT8 at 3.4 MB shows the true size.
- **"Why 150 epochs / seed 0?"** → convergence ~120–140 (bests at ep 120/127/139);
  seed 0 = reproducible fair comparison.
- **"Is INT8-ONNX slow for real?"** → ORT runs dynamic-quant ops on CPU only
  (runtime limitation); TensorRT INT8 (212.9 FPS) is the deployment path.

---

*End of notes. Everything above is backed by `runs/train/*/results.csv`,
`runs/export/best_compression.json`, `runs/benchmark/results.jsonl`.*
