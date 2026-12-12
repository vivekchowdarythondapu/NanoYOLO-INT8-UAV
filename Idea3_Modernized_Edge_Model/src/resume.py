"""Continue Phase 2 after any interruption (power cut, app restart, reboot).

Idempotent — safe to run any number of times:
  * yolov8n  resumed from runs/train/yolov8n/weights/last.pt (if <150 epochs)
  * yolo11n  trained fresh, or resumed from its own last.pt (if it was cut)
  * models that already reached 150 epochs are skipped

Usage: python src/resume.py
"""

import csv
import ctypes
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def _boost_priority() -> None:
    """Run at AboveNormal priority so dataloader workers aren't starved by
    background load (OneDrive, screen capture). Empirically: Normal ->
    ~8-10 min/epoch; AboveNormal -> ~1.5 min/epoch. Must run BEFORE workers
    spawn so they inherit the class.

    NOTE: uses OpenProcess(os.getpid()) instead of GetCurrentProcess() -
    the pseudo-handle gets truncated by ctypes on x64 (SetPriorityClass
    then returns 0 / fails silently). OpenProcess is proven working (the
    powerguard uses the same pattern)."""
    try:
        PROCESS_SET_INFORMATION = 0x0200
        PROCESS_QUERY_INFORMATION = 0x0100
        ABOVE_NORMAL = 0x00008000
        k = ctypes.windll.kernel32
        h = k.OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION,
                          False, os.getpid())
        if h:
            k.SetPriorityClass(h, ABOVE_NORMAL)
            k.CloseHandle(h)
    except Exception:
        pass

from train import load_yaml, train_one  # noqa: E402

MODELS = [
    # (run-dir stem, argument passed to train_one)
    ("yolov8n", "yolov8n.pt"),
    ("yolo11n", "yolo11n.pt"),
    ("e2l_next_yolov8n", "runs/e2l_next/e2l_next_yolov8n.pt"),
    ("e2l_next_yolo11n", "runs/e2l_next/e2l_next_yolo11n.pt"),
]
TARGET_EPOCHS = 150
# Phase gate: yolo11n only starts after the user explicitly approves it
# (create this file -> training of yolo11n is allowed to begin)
GATE = PROJECT_ROOT / "runs" / "train" / "yolo11n.start"


def epochs_done(run_dir: Path) -> int:
    """Rows in results.csv = completed epochs (0 if no run yet)."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def main() -> None:
    _boost_priority()
    cfg = load_yaml(PROJECT_ROOT / "configs" / "train.yaml")

    # mirror train.py: make the dataset yaml path absolute
    data = Path(cfg.get("data", PROJECT_ROOT / "data" / "visdrone" / "visdrone.yaml"))
    if not data.is_absolute():
        data = PROJECT_ROOT / data
    if not data.exists():
        sys.exit(f"[ERROR] dataset yaml not found: {data}")
    cfg["data"] = str(data)

    from ultralytics import YOLO

    for stem, model_arg in MODELS:
        run = PROJECT_ROOT / "runs" / "train" / stem
        n = epochs_done(run)
        last = run / "weights" / "last.pt"

        if n >= TARGET_EPOCHS:
            print(f"[SKIP] {stem}: {n}/{TARGET_EPOCHS} epochs already done", flush=True)
            continue

        if stem == "yolo11n" and not GATE.exists():
            print("[WAITING] yolov8n is complete (150/150).", flush=True)
            print("[WAITING] yolo11n START GATED - waiting for user's "
                  "'start' command (creates runs/train/yolo11n.start).",
                  flush=True)
            return

        if n > 0 and last.exists():
            print(f"[RESUME] {stem}: continuing from epoch {n + 1}/{TARGET_EPOCHS}",
                  flush=True)
            YOLO(str(last)).train(resume=True)
        else:
            print(f"[FRESH] {stem}: starting {TARGET_EPOCHS}-epoch run", flush=True)
            train_one(model_arg, cfg, PROJECT_ROOT)

        print(f"[OK] {stem}: now {epochs_done(run)} epochs", flush=True)

    print("\n=== Phase 3 COMPLETE: E2L-Next trained ===", flush=True)


if __name__ == "__main__":
    main()
