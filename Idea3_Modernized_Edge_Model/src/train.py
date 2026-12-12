"""Train a detector on VisDrone (or any YOLO-format dataset).

Usage:
    # train one model
    python src/train.py --model yolo8n.pt --data data/visdrone/visdrone.yaml --epochs 150

    # train all models listed in configs/train.yaml (fair protocol)
    python src/train.py --config configs/train.yaml

Notes:
- Identical data/epochs/imgsz/seed for every model (fairness rule in PLAN.md).
- Outputs land in runs/train/<model-name>/ (ultralytics default: runs/detect/...).
"""

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one(model: str, cfg: dict, project: Path) -> Path:
    from ultralytics import YOLO

    data = cfg.get("data", str(PROJECT_ROOT / "data/visdrone/visdrone.yaml"))
    epochs = int(cfg.get("epochs", 150))
    imgsz = int(cfg.get("imgsz", 640))
    batch = int(cfg.get("batch", 16))
    seed = int(cfg.get("seed", 0))
    device = cfg.get("device", 0)
    workers = int(cfg.get("workers", 4))
    patience = int(cfg.get("patience", 30))
    name = Path(model).stem  # e.g. yolo8n, yolo11n

    print(f"\n=== Training {name} | data={data} epochs={epochs} "
          f"imgsz={imgsz} batch={batch} seed={seed} ===")

    # model loading: E2L-Next checkpoints (our state_dict format) vs standard
    # ultralytics weights (yolo8n.pt, yolo11n.pt, or a path to best.pt)
    mp = Path(model)
    if mp.suffix == ".pt" and (mp.is_absolute() or (PROJECT_ROOT / mp).exists()):
        path = mp if mp.is_absolute() else PROJECT_ROOT / mp
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from models.se_yolo import is_e2l_next, load_e2l_next
        if is_e2l_next(path):
            yolo = load_e2l_next(path)
            name = path.stem  # e.g. e2l_next_yolo8n
        else:
            yolo = YOLO(str(path))
    else:
        yolo = YOLO(model)  # load pretrained (downloads if needed)
    results = yolo.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
        workers=workers,
        patience=patience,
        project=str(project / "runs" / "train"),
        name=name,
        exist_ok=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"[OK] {name}: best weights -> {best}")
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Train YOLO detector(s) on VisDrone")
    ap.add_argument("--model", type=str, default=None,
                    help="single model to train (e.g. yolo8n.pt or a path)")
    ap.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs/train.yaml"))
    ap.add_argument("--data", type=str, default=None, help="override dataset yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config)) if Path(args.config).exists() else {}
    # CLI overrides
    if args.data:
        cfg["data"] = args.data
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch:
        cfg["batch"] = args.batch
    if args.imgsz:
        cfg["imgsz"] = args.imgsz
    if args.seed is not None:
        cfg["seed"] = args.seed

    # ensure dataset yaml exists before training
    data_path = Path(cfg.get("data", PROJECT_ROOT / "data/visdrone/visdrone.yaml"))
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    if not data_path.exists():
        sys.exit(f"[ERROR] dataset yaml not found: {data_path}\n"
                 "Run Phase 1 first: python -m src.datasets.download_visdrone")
    cfg["data"] = str(data_path)

    models = [args.model] if args.model else cfg.get("models", ["yolo8n.pt"])

    trained = []
    for m in models:
        trained.append(train_one(m, cfg, PROJECT_ROOT))

    print("\n=== All trainings finished ===")
    for p in trained:
        print(" ", p)


if __name__ == "__main__":
    main()
