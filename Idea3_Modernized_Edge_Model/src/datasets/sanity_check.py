"""Phase 1.4 — dataset sanity checks for VisDrone (YOLO format).

Outputs:
  - class histogram (train / val / test-dev) printed + saved as docs/dataset_stats.md
  - 20 random images with ground-truth boxes drawn -> docs/dataset_samples/*.jpg

Usage:
    python -m src.datasets.sanity_check
"""

import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "visdrone"
DOCS = PROJECT_ROOT / "docs"
SAMPLES = DOCS / "dataset_samples"

# BGR colors per class (10 classes)
COLORS = [
    (0, 0, 255), (0, 128, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 255), (255, 128, 0), (0, 128, 128), (128, 128, 0),
]


def load_cfg() -> dict:
    with open(DATA / "visdrone.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_stats(split_dir: Path, names: dict) -> tuple[Counter, int, int]:
    """Return (class counter, n_images, n_labels_missing_pair)."""
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    counter: Counter = Counter()
    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    missing = 0
    for lbl in lbl_dir.glob("*.txt"):
        try:
            with open(lbl, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        counter[int(float(parts[0]))] += 1
        except Exception:  # noqa: BLE001
            missing += 1
    # pairing check: images without labels
    no_label = sum(1 for im in images if not (lbl_dir / (im.stem + ".txt")).exists())
    return counter, len(images), no_label


def draw_samples(n: int = 20) -> list[str]:
    """Draw GT boxes on n random train/val images; save to docs/dataset_samples."""
    SAMPLES.mkdir(parents=True, exist_ok=True)
    names = load_cfg()["names"]
    if isinstance(names, list):
        names = {i: s for i, s in enumerate(names)}

    pool = []
    for split in ("VisDrone2019-DET-train", "VisDrone2019-DET-val"):
        pool.extend((DATA / split / "images").glob("*.jpg"))
    rng = random.Random(0)
    picks = rng.sample(pool, min(n, len(pool)))

    saved = []
    for i, img_path in enumerate(picks):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = (DATA / img_path.parent.parent.name / "labels" / (img_path.stem + ".txt"))
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    p = line.split()
                    if len(p) < 5:
                        continue
                    c = int(float(p[0]))
                    cx, cy, bw, bh = (float(v) for v in p[1:5])
                    x1 = int((cx - bw / 2) * w)
                    y1 = int((cy - bh / 2) * h)
                    x2 = int((cx + bw / 2) * w)
                    y2 = int((cy + bh / 2) * h)
                    color = COLORS[c % len(COLORS)]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
                    label = names.get(c, str(c))
                    cv2.putText(img, label, (x1, max(10, y1 - 3)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
        out = SAMPLES / f"sample_{i:02d}_{img_path.name}"
        cv2.imwrite(str(out), img)
        saved.append(str(out.relative_to(PROJECT_ROOT)))
    return saved


def main() -> None:
    cfg = load_cfg()
    names = cfg["names"]
    if isinstance(names, list):
        names = {i: s for i, s in enumerate(names)}
    nc = int(cfg.get("nc", len(names)))
    print(f"visdrone.yaml: nc={nc}, path={cfg.get('path')}")

    all_counter: Counter = Counter()
    lines = ["# VisDrone2019 dataset stats", ""]
    total_imgs = 0

    for split in ("VisDrone2019-DET-train", "VisDrone2019-DET-val", "VisDrone2019-DET-test-dev"):
        sd = DATA / split
        if not sd.is_dir():
            continue
        counter, n_img, no_label = split_stats(sd, names)
        all_counter += counter
        n_obj = sum(counter.values())
        total_imgs += n_img
        print(f"\n{split}: {n_img} images, {n_obj} objects, {no_label} images without label file")
        print(f"  {'class':<18} {'count':>8} {'share':>7}")
        for cid in range(nc):
            c = counter.get(cid, 0)
            share = (c / n_obj * 100) if n_obj else 0
            print(f"  {names.get(cid, cid):<18} {c:>8} {share:>6.1f}%")
        lines += [f"## {split}", "", f"- images: {n_img}", f"- objects: {n_obj}",
                  "", "| class | count | share |", "|---|---:|---:|"]
        for cid in range(nc):
            c = counter.get(cid, 0)
            share = (c / n_obj * 100) if n_obj else 0
            lines.append(f"| {names.get(cid, cid)} | {c} | {share:.1f}% |")
        lines.append("")

    n_obj_total = sum(all_counter.values())
    print(f"\nTOTAL: {total_imgs} images, {n_obj_total} objects")
    print("\nOverall class imbalance (top):")
    for cid, c in all_counter.most_common(nc):
        print(f"  {names.get(cid, cid):<18} {c:>8} ({c / n_obj_total * 100:.1f}%)")

    lines += [f"## Overall", "", f"- images: {total_imgs}", f"- objects: {n_obj_total}",
              "", "| class | count | share |", "|---|---:|---:|"]
    for cid, c in all_counter.most_common(nc):
        lines.append(f"| {names.get(cid, cid)} | {c} | {c / n_obj_total * 100:.1f}% |")

    print("\n[1/2] drawing 20 sample images with GT boxes ...")
    saved = draw_samples(20)
    print(f"  -> {len(saved)} images saved in {SAMPLES.relative_to(PROJECT_ROOT)}")
    lines += ["", f"## Sample visualizations", "",
              f"{len(saved)} images with ground-truth boxes: `docs/dataset_samples/`"]
    lines.append("")

    DOCS.mkdir(exist_ok=True)
    (DOCS / "dataset_stats.md").write_text("\n".join(lines), encoding="utf-8")
    with open(DOCS / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump({"images": total_imgs, "objects": n_obj_total,
                   "classes": {names.get(k, str(k)): v for k, v in all_counter.most_common()}}, f, indent=2)
    print(f"[OK] saved docs/dataset_stats.md + docs/dataset_stats.json")
    print("[DONE] Phase 1.4 sanity checks passed")


if __name__ == "__main__":
    main()
