#!/usr/bin/env python3
"""Compare two outline images (CPU, no torch).

The first outline is treated as the prediction, the second as the
target (reference). Both must be the same size and stored dark-on-white
(the MCED convention: dark px = edge). An optional gray map is used for:

  * --gate-by-gray: restrict the comparison to in-gray pixels
    (mirrors `pixel_loss(mask=...)` in training)
  * in-gray / outside-gray breakdown of overshoot / undershoot, so you
    can see whether the prediction's "extra" edges sit on top of the
    multi-Canny map or hallucinate outside it.

Reports:
  * overshoot_px  = pred=edge AND target=bg
  * undershoot_px = pred=bg   AND target=edge
  * wrong_px      = overshoot + undershoot
  * |pred_edge - target_edge|   pixel-count delta and ratio
  * balanced "wrong rate" = 0.5*(overshoot/bg + undershoot/edge), in
    [0, 1] — same metric as `wrong_bal` in train.py.

Usage:
    python tools/compare_outlines.py <pred> <target> [--gray <gray>]
        [--edge-thr 128] [--gate-by-gray]

Pred/target/gray may each be a single image, or all three may be
directories (paired by filename stem).
"""
from __future__ import annotations

import math
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

def strength_of(u8: int) -> float:
    """Cumulative per-pixel strength for a stored multi-Canny u8 value.

    Exponential decay  s(x) = 1000 · 0.004^(x/254):
      s(0)   = 1000      (strongest edge)
      s(254) = 4         (weakest non-background edge)
      s(255) = 0         (background — hard-coded)
    """
    if u8 >= 255:
        return 0.0
    return 1000.0 * math.pow(0.004, u8 / 254.0)


# precomputed once, no per-pixel math
_STRENGTH_LUT = [strength_of(v) for v in range(256)]



def _to_edge_bool(img_u8: np.ndarray, edge_thr: int) -> np.ndarray:
    """dark-on-white -> True where edge (dark)."""
    return img_u8 < edge_thr


def _pct(num: int, den: int) -> str:
    if den == 0:
        return "  n/a "
    return f"{100.0 * num / den:6.3f}%"


def compare_one(pred_path: Path, target_path: Path, gray_path: Path | None,
                edge_thr: int) -> None:
    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
    tgt = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
    if pred is None or tgt is None:
        print(f"[skip] cannot read pred/target for {pred_path.name}",
              file=sys.stderr)
        return
    if pred.shape != tgt.shape:
        print(f"[skip] shape mismatch {pred_path.name}: "
              f"pred={pred.shape} target={tgt.shape}", file=sys.stderr)
        return

    gray = None
    if gray_path is not None:
        gray = cv2.imread(str(gray_path), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != pred.shape:
            print(f"[skip] gray missing or wrong shape for {pred_path.name}",
                  file=sys.stderr)
            return

    p_edge = _to_edge_bool(pred, edge_thr)
    t_edge = _to_edge_bool(tgt, edge_thr)

    overshoot = p_edge & ~t_edge
    undershoot = ~p_edge & t_edge
    union =  p_edge | t_edge

    print(f"== {pred_path.name}  vs  {target_path.name}  "
          f"({pred.shape[1]}x{pred.shape[0]}) ==")

    total = int(union.sum())
    print("total=",total)
    pe = int(p_edge.sum()); te = int(t_edge.sum())
    over = int(overshoot.sum()); under = int(undershoot.sum())
    wrong = over + under
    print("wrong=",wrong)
    loss = wrong / total if total > 0 else 0.0
    print("loss=",loss)

    if gray is not None:
        in_gray = gray < 255
        n_in = int(in_gray.sum())
        print("n_in=",n_in)
    print()


def _iter_pairs(pred: Path, target: Path, gray: Path | None):
    if pred.is_file() and target.is_file():
        yield pred, target, gray
        return
    if not pred.is_dir() or not target.is_dir():
        print("pred and target must both be files or both be dirs",
              file=sys.stderr)
        return
    for f in sorted(pred.iterdir()):
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
            continue
        stem = f.stem
        # find target with the same stem, any image ext
        tgt = next((target / f"{stem}{ext}" for ext in IMAGE_EXTS
                    if (target / f"{stem}{ext}").exists()), None)
        if tgt is None:
            print(f"[skip] no target for {f.name}", file=sys.stderr)
            continue
        gp = None
        if gray is not None:
            if gray.is_dir():
                gp = next((gray / f"{stem}{ext}" for ext in IMAGE_EXTS
                           if (gray / f"{stem}{ext}").exists()), None)
                if gp is None:
                    print(f"[skip] no gray for {f.name}", file=sys.stderr)
                    continue
            else:
                gp = gray
        yield f, tgt, gp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pred", type=Path,
                    help="prediction outline (image or dir)")
    ap.add_argument("target", type=Path,
                    help="reference outline (image or dir)")
    ap.add_argument("--gray", type=Path, default=None,
                    help="optional multi-Canny gray map (image or dir) "
                         "for in/out gray breakdown")
    args = ap.parse_args()
    edge_thr = 128

    n = 0
    for p, t, g in _iter_pairs(args.pred, args.target, args.gray):
        compare_one(p, t, g, edge_thr)
        n += 1
    if n == 0:
        print("no pairs compared", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
