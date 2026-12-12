"""1-epoch smoke test for the E2L-Next Phase 3 pipeline.

Proves: real data loading -> SE-wrapped forward -> loss backward ->
validation mAP -> ultralytics checkpoint save (pickle of SE layers).

NOTE: everything runs under a __main__ guard - on Windows the dataloader
workers re-import this file, so top-level training code would recurse.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(ROOT / "src"))

    import torch.nn as nn
    from models.se_yolo import load_e2l_next

    yolo = load_e2l_next(ROOT / "runs/e2l_next/e2l_next_yolov8n.pt")

    print("--- structure (first 14 layers) ---")
    for i, m in enumerate(list(yolo.model.model)[:14]):
        if isinstance(m, nn.Sequential):
            cls, inner = "Sequential(SE)", m[0].__class__.__name__
        else:
            cls, inner = m.__class__.__name__, ""
        f_val = str(getattr(m, "f", "?"))  # f can be an int or a list (Concat)
        i_val = str(getattr(m, "i", "?"))
        print(f"{i:2d}: {cls:16s} f={f_val:>6} i={i_val:>3} {inner}")

    yolo.train(
        data=str(ROOT / "data/visdrone/visdrone.yaml"),
        epochs=1,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,  # 4 workers (train+val) spawn 8 torch procs ~12 GB -> OOM here
        seed=0,
        project=str(ROOT / "runs/smoke"),
        name="e2l_1ep",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    print("SMOKE OK")


if __name__ == "__main__":
    main()
