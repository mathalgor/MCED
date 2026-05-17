#!/usr/bin/env python3
"""Estimate the edge / non-edge pixel ratio INSIDE multi-Canny segments.

Useful when picking --edge-weight for `mced-train --gate-by-gray`:

  * `e/total` — fraction of in-gray pixels that the outline marks as edge.
  * `e/bg`   — edge-to-background ratio inside gray. This is roughly the
    "natural" edge_weight (i.e. the value at which gated balanced loss
    behaves like gated unbalanced loss). The sweet spot for balanced
    training is usually slightly above this, e.g. 1.3-1.6x.

Usage:

    mced-edge-ratio <gray_dir> <mask_dir>

Assumes the dark-on-white convention used by mced-gen-gray / the dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gray_dir", type=Path)
    ap.add_argument("mask_dir", type=Path)
    ap.add_argument("--mask-thr", type=int, default=128,
                    help="dark threshold for the mask: a pixel counts as "
                         "edge if its stored value is < this (default 128)")
    args = ap.parse_args()

    for d in (args.gray_dir, args.mask_dir):
        if not d.is_dir():
            print(f"not a directory: {d}", file=sys.stderr)
            return 1

    total_edge = total_bg_in_gray = total_outside_gray = 0
    n_pairs = 0
    for gp in sorted(args.gray_dir.iterdir()):
        if not gp.is_file() or gp.suffix.lower() not in IMAGE_EXTS:
            continue
        # Match on stem so .png / .jpg pairings work.
        candidates = [args.mask_dir / f"{gp.stem}{ext}" for ext in IMAGE_EXTS]
        mp = next((p for p in candidates if p.exists()), None)
        if mp is None:
            continue
        g = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if g is None or m is None or g.shape != m.shape:
            continue
        in_gray = g < 255                  # gray has a segment here
        edge = (m < args.mask_thr) & in_gray
        total_edge += int(edge.sum())
        total_bg_in_gray += int((in_gray & ~edge).sum())
        total_outside_gray += int((~in_gray).sum())
        n_pairs += 1

    if n_pairs == 0:
        print("no matched (gray, mask) pairs found", file=sys.stderr)
        return 1

    in_gray_total = total_edge + total_bg_in_gray
    if in_gray_total == 0:
        print("no in-gray pixels — empty gray maps?", file=sys.stderr)
        return 1

    edge_frac_in_gray = total_edge / in_gray_total
    natural_ew = total_edge / max(1, total_bg_in_gray)
    suggested_low = natural_ew * 1.0
    suggested_high = natural_ew * 1.6
    full_image_total = in_gray_total + total_outside_gray
    edge_frac_full = total_edge / max(1, full_image_total)

    print(f"pairs scanned:                {n_pairs}")
    print(f"edge px:                      {total_edge:,}")
    print(f"in-gray non-edge px:          {total_bg_in_gray:,}")
    print(f"outside-gray px (full image): {total_outside_gray:,}")
    print()
    print(f"edge / in-gray (gated view):  {edge_frac_in_gray:.3f}")
    print(f"edge / full-image (no gate):  {edge_frac_full:.4f}")
    print()
    print(f"natural edge_weight (= e/bg inside gray): {natural_ew:.3f}")
    print(f"suggested sweep for --gate-by-gray:       "
          f"{suggested_low:.2f}, {(suggested_low+suggested_high)/2:.2f}, "
          f"{suggested_high:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
