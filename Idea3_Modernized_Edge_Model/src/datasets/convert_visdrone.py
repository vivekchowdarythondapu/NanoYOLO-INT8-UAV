"""Convert VisDrone2019-DET annotations to YOLO format.

VisDrone DET annotation line format (comma separated, 8 fields):
    <bbox_left>, <bbox_top>, <bbox_width>, <bbox_height>, <score>,
    <object_category>, <truncation>, <occlusion>

VisDrone categories (1-indexed):
    1 pedestrian        2 people         3 bicycle        4 car
    5 van               6 truck          7 tricycle       8 awning-tricycle
    9 bus              10 motorbike     11 others        (0 = ignored region)

YOLO format (one .txt per image, space separated):
    <class_id> <x_center> <y_center> <width> <height>   (all normalized 0-1)

Usage:
    python src/datasets/convert_visdrone.py \
        --src data/visdrone_raw \
        --dst data/visdrone

Expected --src layout:
    visdrone_raw/
      VisDrone2019-train/images/*.jpg + annotations/*.txt
      VisDrone2019-val/images/*.jpg   + annotations/*.txt
      VisDrone2019-test-dev/images/*.jpg + annotations/*.txt
(or the flattened variants: <split>/images, <split>/annotations)
"""

import argparse
import shutil
from pathlib import Path

# VisDrone category id (1..11) -> YOLO class id (0..9); category 11 ('others') dropped.
CLASS_MAP = {
    1: 0,   # pedestrian
    2: 1,   # people
    3: 2,   # bicycle
    4: 3,   # car
    5: 4,   # van
    6: 5,   # truck
    7: 6,   # tricycle
    8: 7,   # awning-tricycle
    9: 8,   # bus
    10: 9,  # motorbike
    # 11 'others' -> dropped
}

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motorbike",
]

SPLIT_ALIASES = {
    "VisDrone2019-train": "train",
    "VisDrone2019-val": "val",
    "VisDrone2019-test-dev": "test",
    "train": "train",
    "val": "val",
    "valid": "val",
    "test-dev": "test",
    "test": "test",
}


def find_split_dirs(src: Path) -> dict[str, Path]:
    """Locate annotation dirs for train/val/test under various layouts."""
    found: dict[str, Path] = {}
    # Layout A: src/<named split>/annotations
    for p in src.iterdir():
        if p.is_dir() and p.name in SPLIT_ALIASES:
            ann_dir = p / "annotations"
            if ann_dir.is_dir():
                found.setdefault(SPLIT_ALIASES[p.name], ann_dir)
    # Layout B: src/annotations-train etc. (rare) — not handled, user can rename
    return found


def convert_annotation_file(ann_path: Path, img_w: int, img_h: int) -> list[str]:
    """Convert one VisDrone annotation file to YOLO lines."""
    yolo_lines: list[str] = []
    if not ann_path.exists():
        return yolo_lines
    for raw in ann_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.replace(",", " ").split()]
        if len(parts) < 7:
            continue
        try:
            x, y, w, h = (float(parts[0]), float(parts[1]),
                          float(parts[2]), float(parts[3]))
            cat = int(parts[5])
        except ValueError:
            continue

        cls = CLASS_MAP.get(cat)
        if cls is None:          # category 11 'others' or unknown -> skip
            continue
        if w <= 1 or h <= 1:     # degenerate boxes (often ignore regions)
            continue

        # Clamp to image bounds
        x = max(0.0, x)
        y = max(0.0, y)
        w = min(w, img_w - x)
        h = min(h, img_h - y)
        if w <= 1 or h <= 1:
            continue

        xc = (x + w / 2.0) / img_w
        yc = (y + h / 2.0) / img_h
        nw = w / img_w
        nh = h / img_h
        # Guard against rounding outside [0,1]
        xc, yc = min(max(xc, 0.0), 1.0), min(max(yc, 0.0), 1.0)
        nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
        yolo_lines.append(f"{cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
    return yolo_lines


def image_size(image_path: Path) -> tuple[int, int] | None:
    """Read image size cheaply (cv2 if available, else PIL, else struct)."""
    try:
        import cv2
        img = cv2.imread(str(image_path))
        if img is not None:
            h, w = img.shape[:2]
            return w, h
    except ImportError:
        pass
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            return im.size
    except ImportError:
        pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="VisDrone -> YOLO converter")
    ap.add_argument("--src", type=Path, required=True, help="raw VisDrone root")
    ap.add_argument("--dst", type=Path, required=True, help="output YOLO dataset root")
    ap.add_argument("--copy-images", action="store_true",
                    help="copy images into dst (default: create symlinks on POSIX / skip copy)")
    args = ap.parse_args()

    ann_dirs = find_split_dirs(args.src)
    if not ann_dirs:
        raise SystemExit(
            f"No 'annotations' folders found under {args.src}. "
            "Expected layout: <split>/annotations/*.txt (e.g. VisDrone2019-train/annotations)."
        )

    dst = args.dst
    for split in ann_dirs:
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_imgs, total_labels, empty_imgs = 0, 0, 0

    for split, ann_dir in ann_dirs.items():
        # locate images dir next to annotations (common layouts)
        candidates = [
            ann_dir.parent / "images",
            ann_dir.parent,
            args.src / "images" / split,
            args.src / split / "images",
        ]
        img_dir = next((c for c in candidates if c.is_dir() and
                        any(c.glob("*.jpg")) or any(c.glob("*.png"))), None)
        if img_dir is None:
            print(f"[WARN] no image dir found for split '{split}', skipping")
            continue

        images = sorted([*img_dir.glob("*.jpg"), *img_dir.glob("*.png")])
        for img_path in images:
            ann_path = ann_dir / (img_path.stem + ".txt")
            size = image_size(img_path)
            if size is None:
                print(f"[WARN] cannot read size of {img_path}, skipping")
                continue
            w, h = size
            yolo_lines = convert_annotation_file(ann_path, w, h)

            # image destination
            dst_img = dst / "images" / split / img_path.name
            if args.copy_images:
                if not dst_img.exists():
                    shutil.copy2(img_path, dst_img)
            else:
                if not dst_img.exists():
                    try:
                        dst_img.hardlink_to(img_path)   # Windows-friendly
                    except OSError:
                        shutil.copy2(img_path, dst_img)

            (dst / "labels" / split / (img_path.stem + ".txt")).write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )
            total_imgs += 1
            if yolo_lines:
                total_labels += 1
            else:
                empty_imgs += 1

        print(f"[OK] split '{split}': processed images from {img_dir}")

    # dataset yaml
    yaml_text = f"""# VisDrone2019-DET in YOLO format (generated by convert_visdrone.py)
path: {dst.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
""" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))

    (dst / "visdrone.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"\nDone. images={total_imgs}, with-labels={total_labels}, empty={empty_imgs}")
    print(f"Dataset yaml: {(dst / 'visdrone.yaml')}")


if __name__ == "__main__":
    main()
