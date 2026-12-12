"""E2L-Next builder: modern nano-YOLO + SE attention (the paper's key idea).

We keep the base paper's signature technique — the SE (Squeeze-and-Excitation)
channel-attention block (paper Eqs. 1-3) — but transplant it onto a modern
backbone (YOLOv8n / YOLO11n) instead of the paper's old MobileNet+YOLOv4.

SE block (paper Eqs. 1-3, reduction ratio r configurable; paper uses r=4):
    Squeeze:    z_c = global_avg_pool(u_c)                  (Eq. 1)
    Excitation: s   = sigmoid(W2 . ReLU(W1 . z))            (Eq. 2)
    Reweight:   out = s_c . u_c                             (Eq. 3)

Design notes:
- Backbone stages are found DYNAMICALLY (all C2f/C3k2 blocks before the first
  Upsample/Concat layer) — no hardcoded indices, works for v8 and v11.
- Output channels of each stage are recorded with forward hooks on a dummy
  pass — no manual channel tables.
- Saves a weights_only-safe checkpoint dict (state_dict + metadata), not a
  pickled module (PyTorch >= 2.6 defaults to weights_only=True).

Usage:
    python -m src.models.se_yolo --arch yolo8n --reduction 4 --out runs/e2l_next/e2l_next_yolo8n.pt
    python -m src.models.se_yolo --arch yolo11n --reduction 4 --out runs/e2l_next/e2l_next_yolo11n.pt

Then train it:
    python src/train.py --model runs/e2l_next/e2l_next_yolo8n.pt
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Layer class names that mark the start of the detection head (end of backbone)
HEAD_MARKERS = ("Upsample", "Concat")
# Layer class names inside the backbone that we wrap with SE
BACKBONE_BLOCKS = ("C2f", "C3k2", "C3")
CHECKPOINT_FORMAT = "e2l_next_v1"


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block (paper Eqs. 1-3)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)                     # Eq. 1 squeeze
        self.fc1 = nn.Linear(channels, hidden, bias=True)       # Eq. 2 W1
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, channels, bias=True)       # Eq. 2 W2
        self.sigmoid = nn.Sigmoid()                             # Eq. 2 sigma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        z = self.pool(x).view(b, c)                             # (B, C)
        s = self.sigmoid(self.fc2(self.act(self.fc1(z))))       # (B, C)
        return x * s.view(b, c, 1, 1)                           # Eq. 3 reweight


def _get_layers(model: nn.Module) -> nn.Sequential:
    """Return the nn.Sequential holding the layer list (ultralytics DetectionModel)."""
    if isinstance(model, nn.Sequential):
        return model
    if hasattr(model, "model") and isinstance(model.model, nn.Sequential):
        return model.model
    raise TypeError(f"Cannot locate layer container in {type(model)}")


def _backbone_boundary(layers: nn.Sequential) -> int:
    """Index of the first head layer (Upsample/Concat) = end of backbone."""
    for idx, layer in enumerate(layers):
        if layer.__class__.__name__ in HEAD_MARKERS:
            return idx
    return len(layers)


def _probe_channels(model: nn.Module, layers: nn.Sequential,
                    boundary: int, imgsz: int = 640) -> dict[int, int]:
    """Record output channel count of every backbone layer via forward hooks."""
    shapes: dict[int, int] = {}

    def make_hook(idx):
        def hook(_m, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor) and t.dim() == 4:
                shapes[idx] = t.shape[1]
        return hook

    handles = [layers[i].register_forward_hook(make_hook(i)) for i in range(boundary)]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, imgsz, imgsz))
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()
    return shapes


def insert_se(model: nn.Module, reduction: int = 4, imgsz: int = 640) -> nn.Module:
    """Wrap every backbone C2f/C3k2 stage with an SEBlock.

    Wrapping replaces layers[idx] in place (Sequential(inner, SEBlock)), so
    layer indices — used by ultralytics Concat/Detect 'from' references —
    stay valid.
    """
    layers = _get_layers(model)
    boundary = _backbone_boundary(layers)
    channels = _probe_channels(model, layers, boundary, imgsz)

    wrapped = 0
    for idx in range(boundary):
        inner = layers[idx]
        cname = inner.__class__.__name__
        # skip if already wrapped
        if isinstance(inner, nn.Sequential):
            continue
        if cname in BACKBONE_BLOCKS and idx in channels:
            box = nn.Sequential(inner, SEBlock(channels[idx], reduction=reduction))
            # ultralytics' forward (tasks.py _predict_once) reads m.f (graph
            # connection) and m.i (layer index) straight off each layer module,
            # and m.np/m.type when profiling - copy them onto the wrapper.
            # Plain nn.Sequential stays pickle-safe (no custom class needed
            # when ultralytics pickles the model into last.pt/best.pt).
            setattr(box, "f", getattr(inner, "f", -1))
            setattr(box, "i", getattr(inner, "i", idx))
            if hasattr(inner, "np"):
                setattr(box, "np", getattr(inner, "np"))
            if hasattr(inner, "type"):
                setattr(box, "type", getattr(inner, "type"))
            layers[idx] = box
            wrapped += 1
    return model, wrapped, boundary


def _normalize_arch(arch: str) -> str:
    """Map shorthand names to official ultralytics asset names.

    yolo8n -> yolov8n (the v8-v10 families are published as 'yolov8n.pt'),
    while yolo11n stays as-is (v11+ dropped the 'v': 'yolo11n.pt').
    """
    import re

    stem = arch.replace(".pt", "").replace(".yaml", "")
    m = re.fullmatch(r"yolo(\d{1,2})[nslmx]?", stem)
    if m and int(m.group(1)) <= 10:
        return "yolov" + stem[4:]
    return stem


def build_e2l_next(arch: str = "yolo8n", reduction: int = 4,
                   pretrained: bool = True):
    """Build E2L-Next = modern nano YOLO + SE blocks. Returns ultralytics YOLO."""
    from ultralytics import YOLO

    stem = _normalize_arch(arch)
    weights = f"{stem}.pt" if pretrained else f"{stem}.yaml"
    yolo = YOLO(weights)

    model, wrapped, boundary = insert_se(yolo.model, reduction=reduction)
    n_se = sum(1 for m in model.modules() if isinstance(m, SEBlock))
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[OK] E2L-Next built: arch={stem}, backbone layers 0..{boundary - 1}, "
          f"SE wrapped={wrapped} (blocks={n_se}), reduction={reduction}, "
          f"params={n_params:.2f}M")
    return yolo


def save_e2l_next(yolo, arch: str, reduction: int, out: Path) -> Path:
    """Save a weights_only-safe checkpoint (state_dict + metadata)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "arch": arch.replace(".pt", "").replace(".yaml", ""),
            "reduction": reduction,
            "state_dict": yolo.model.state_dict(),
        },
        out,
    )
    print(f"[SAVED] {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def load_e2l_next(path: Path):
    """Rebuild E2L-Next from a checkpoint saved by save_e2l_next. Returns YOLO."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not (isinstance(ckpt, dict) and ckpt.get("format") == CHECKPOINT_FORMAT):
        raise ValueError(f"{path} is not an E2L-Next checkpoint")
    yolo = build_e2l_next(ckpt["arch"], ckpt["reduction"], pretrained=False)
    missing, unexpected = yolo.model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing or unexpected:
        print(f"[WARN] state_dict mismatch: missing={len(missing)} unexpected={len(unexpected)}")
    print(f"[OK] loaded E2L-Next weights from {path}")
    return yolo


def is_e2l_next(path: Path) -> bool:
    """True if path is an E2L-Next checkpoint (safe to call on any .pt)."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        return isinstance(ckpt, dict) and ckpt.get("format") == CHECKPOINT_FORMAT
    except Exception:  # noqa: BLE001 - not our format (normal ultralytics .pt etc.)
        return False


def verify_forward(yolo) -> None:
    """Sanity: run one dummy image through the model."""
    import numpy as np
    dummy = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    res = yolo.predict(dummy, imgsz=640, verbose=False)
    print(f"[VERIFY] forward OK, dummy prediction produced {len(res[0].boxes)} box(es)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build E2L-Next (nano-YOLO + SE attention)")
    ap.add_argument("--arch", type=str, default="yolo8n",
                    help="base architecture: yolo8n | yolo11n")
    ap.add_argument("--reduction", type=int, default=4,
                    help="SE reduction ratio (paper uses 4)")
    ap.add_argument("--out", type=str,
                    default="runs/e2l_next/e2l_next_yolo8n.pt",
                    help="where to save the initialized model")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="build from YAML (random init) instead of COCO weights")
    args = ap.parse_args()

    yolo = build_e2l_next(args.arch, args.reduction, pretrained=not args.no_pretrained)
    verify_forward(yolo)

    out = PROJECT_ROOT / args.out
    save_e2l_next(yolo, args.arch, args.reduction, out)

    # round-trip check: reload what we just saved
    yolo2 = load_e2l_next(out)
    verify_forward(yolo2)
    print(f"Train with:\n  python src/train.py --model {args.out}")


if __name__ == "__main__":
    main()
