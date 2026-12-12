"""Download VisDrone2019-DET (YOLO format) from HuggingFace.

Source: https://huggingface.co/datasets/banu4prasad/VisDrone-Dataset
Already converted to Ultralytics YOLO layout (images/ + labels/ pairs),
so NO annotation conversion is needed for this source.

- Resumable: files that already exist with the correct size are skipped.
- Threaded (8 workers) with retries.
- After download, scans labels to determine the real class count and
  writes data/visdrone/visdrone.yaml automatically.

Usage:
    python -m src.datasets.download_visdrone                 # train + val + test-dev
    python -m src.datasets.download_visdrone --splits train val
    python -m src.datasets.download_visdrone --splits test-dev
"""

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "banu4prasad/VisDrone-Dataset"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEST = PROJECT_ROOT / "data" / "visdrone"
UA = "Team12-UAV-Project/1.0 (final-year-project)"

# Class names documented in the dataset README (11 categories).
ALL_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck",
    "tricycle", "awning-tricycle", "bus", "motor", "others",
]

SPLIT_PREFIX = {
    "train": "VisDrone2019-DET-train/",
    "val": "VisDrone2019-DET-val/",
    "test-dev": "VisDrone2019-DET-test-dev/",
    "test-challenge": "VisDrone2019-DET-test-challenge/",  # images only, no labels
}


def list_repo_files() -> list[dict]:
    """Fetch the full file tree of the HF repo (paginated)."""
    url = f"{API}?recursive=true&limit=1000"
    files: list[dict] = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    batch = json.load(resp)
                    link = resp.headers.get("Link", "") or resp.headers.get("link", "")
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 4:
                    raise
                print(f"  [retry {attempt + 1}] tree list: {e}")
                time.sleep(2 * (attempt + 1))
        files.extend(f for f in batch if f.get("type") == "file")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return files


def download_file(entry: dict) -> tuple[str, bool, str]:
    """Download one file. Returns (path, ok, message)."""
    rel = entry["path"]
    expected = int(entry.get("size") or 0)
    dest = DEST / rel

    if dest.exists() and dest.stat().st_size == expected:
        return rel, True, "skip(exists)"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{RESOLVE}/{rel}"

    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            size = tmp.stat().st_size
            if expected and size != expected:
                raise IOError(f"size mismatch {size} != {expected}")
            tmp.replace(dest)
            return rel, True, "downloaded"
        except Exception as e:  # noqa: BLE001
            if attempt == 5:
                return rel, False, f"FAILED: {e}"
            time.sleep(1.5 * (attempt + 1))
    return rel, False, "FAILED"


def write_yaml() -> Path:
    """Scan downloaded labels, determine nc, write visdrone.yaml."""
    max_id = -1
    n_lbl = 0
    for lbl in DEST.rglob("*.txt"):
        if ".part" in lbl.suffix:
            continue
        n_lbl += 1
        try:
            with open(lbl, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        max_id = max(max_id, int(float(parts[0])))
        except Exception:  # noqa: BLE001
            continue

    nc = max_id + 1 if max_id >= 0 else len(ALL_NAMES)
    names = ALL_NAMES[:nc]

    splits_present = []
    if (DEST / "VisDrone2019-DET-train" / "images").is_dir():
        splits_present.append("train")
    if (DEST / "VisDrone2019-DET-val" / "images").is_dir():
        splits_present.append("val")

    yaml_path = DEST / "visdrone.yaml"
    lines = [
        f"path: {DEST.as_posix()}",
    ]
    if "train" in splits_present:
        lines.append("train: VisDrone2019-DET-train/images")
    if "val" in splits_present:
        lines.append("val: VisDrone2019-DET-val/images")
    if (DEST / "VisDrone2019-DET-test-dev" / "images").is_dir():
        lines.append("test: VisDrone2019-DET-test-dev/images")
    lines.append("")
    lines.append(f"nc: {nc}")
    lines.append("names:")
    for i, n in enumerate(names):
        lines.append(f"  {i}: {n}")
    lines.append("")

    yaml_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] {n_lbl} label files scanned -> nc={nc}, names={names}")
    print(f"[OK] wrote {yaml_path}")
    return yaml_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Download VisDrone (YOLO format) from HuggingFace")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test-dev"],
                    choices=list(SPLIT_PREFIX), help="which splits to download")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    prefixes = [SPLIT_PREFIX[s] for s in args.splits]
    print(f"[1/3] listing repo files for splits: {args.splits} ...")
    all_files = list_repo_files()
    todo = [f for f in all_files if any(f["path"].startswith(p) for p in prefixes)]
    print(f"[2/3] {len(todo)} files to fetch "
          f"({sum(int(f.get('size') or 0) for f in todo) / 1e9:.2f} GB)")

    ok = fail = skip = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_file, f): f for f in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rel, success, msg = fut.result()
            if success:
                ok += 1
                if msg == "skip(exists)":
                    skip += 1
            else:
                fail += 1
                print(f"  [FAIL] {rel}: {msg}")
            if i % 500 == 0:
                rate = i / max(time.time() - t0, 1)
                eta = (len(todo) - i) / max(rate, 1)
                print(f"  ... {i}/{len(todo)} ({ok} ok, {fail} failed), "
                      f"elapsed {time.time() - t0:.0f}s, ETA {eta:.0f}s")

    print(f"[3/3] done: {ok} ok ({skip} already present), {fail} failed, "
          f"{time.time() - t0:.0f}s")
    write_yaml()
    if fail:
        print("[WARN] some files failed — re-run this command to resume (it skips existing files).")
        raise SystemExit(1)
    print("[DONE] dataset ready at", DEST)


if __name__ == "__main__":
    main()
