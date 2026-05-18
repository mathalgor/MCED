#!/usr/bin/env python3
"""Per-image pixel statistics + histogram (CPU, no torch).

Reports for each image (gray or outline, stored dark-on-white):
  * total pixels
  * non-zero pixels (stored u8 != 0)            -> "background-ish" for dark-on-white
  * zero pixels        (stored u8 == 0)         -> "edge-ish" for dark-on-white
  * edge pixels under the dark-on-white convention used by MCED:
        edge iff stored < --edge-thr (default 128)
  * per-value histogram (one row per u8 value 0..255; empty rows omitted)

For multi-Canny gray maps the per-pixel "strength" reflects how confidently
the pixel survived the Canny sweep — strongest at u8=0, weakest just below
u8=255. With --strength each pixel is weighted individually:

  strength(u8 = 0)   = 1000     (strongest edge)
  strength(u8 = 254) = 4        (weakest non-background edge)
  intermediate values fall off exponentially between those two
  strength(u8 = 255) = 0        (background — never an edge)

With --cumul the histogram becomes cumulative: row at value V holds the
count (and weighted mass) of all pixels with u8 <= V.

Usage:
    python tools/img_stats.py <path> [<path> ...] [--edge-thr 128]
        [--strength] [--cumul]

A path may be a single image file or a directory (scanned non-recursively).
"""
from __future__ import annotations

import argparse
import math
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


def _iter_inputs(paths: list[Path]):
    for p in paths:
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    yield f
        elif p.is_file():
            yield p
        else:
            print(f"[skip] not a file or dir: {p}", file=sys.stderr)


def _value_counts(img: np.ndarray) -> np.ndarray:
    """Per-value counts, 256 entries."""
    return np.bincount(img.ravel(), minlength=256)


def _format_hist(img: np.ndarray, strength: bool, cumul: bool) -> str:
    """One row per u8 value (empty rows skipped). Strength is applied
    per-pixel (count[v] * strength_of(v)); cumulative variants are the
    running sums of the per-value series."""
    counts = _value_counts(img).astype(np.int64)             # (256,)
    lut = np.array(_STRENGTH_LUT, dtype=np.float64)
    if cumul:
        counts = np.cumsum(counts)
        # cumulative: count up to V, then multiplied by ONE strength value
        # (strength of V — the weakest pixel still included)
        weighted = counts * lut if strength else None
    else:
        # per-value: count at V multiplied by strength(V) — same shape
        # because every pixel in row V has value V exactly.
        weighted = counts * lut if strength else None

    total_c = max(int(counts[-1] if cumul else counts.sum()), 1)
    if strength:
        # In cumul mode the weighted curve is NOT monotonic (count grows
        # but per-row strength shrinks faster), so normalise % to the peak
        # instead of [-1] (which is 0 because strength(255)=0).
        peak_w = max(float(weighted.max()), 1.0)
        total_w = peak_w if cumul else max(float(weighted.sum()), 1.0)
    peak_c = max(int(counts.max()), 1)
    width = 40

    lines = []
    if strength:
        head = ("val   count          %        weighted         %"
                if not cumul else
                "<=val cumul_count     %    cumul_weighted     %")
    else:
        head = ("val   count          %"
                if not cumul else
                "<=val cumul_count     %")
    lines.append("  " + head + "     (bar)")

    prev_c = -1
    prev_w = -1
    for v in range(256):
        c = int(counts[v])
        if c == 0:
            continue
        if cumul:
            # Skip rows where neither column changed — keeps the listing
            # to the actual transitions. Round weighted to int for the
            # dedup check (sub-unit changes aren't worth a new row).
            wv_now = int(round(float(weighted[v]))) if strength else -1
            if c == prev_c and wv_now == prev_w:
                continue
            prev_c, prev_w = c, wv_now
        pct_c = 100.0 * c / total_c
        if strength:
            wv = float(weighted[v])
            pct_w = 100.0 * wv / total_w
            bar = "#" * int(round(width * wv / peak_w))
            lines.append(f"  {v:3d}   {c:12,d}  {pct_c:6.3f}%  "
                         f"{wv:16,.2f}  {pct_w:6.3f}%  {bar}")
        else:
            bar = "#" * int(round(width * c / peak_c))
            lines.append(f"  {v:3d}   {c:12,d}  {pct_c:6.3f}%  {bar}")
    return "\n".join(lines)


def analyse(path: Path, edge_thr: int, strength: bool, cumul: bool) -> None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[skip] cannot read: {path}", file=sys.stderr)
        return
    total = int(img.size)
    nz = int(np.count_nonzero(img))
    zero = total - nz
    edge_dw = int((img < edge_thr).sum())     # dark-on-white: dark = edge
    bg_dw = total - edge_dw
    mn, mx = int(img.min()), int(img.max())
    mean = float(img.mean())

    print(f"== {path}  ({img.shape[1]}x{img.shape[0]}) ==")
    print(f"  total px:        {total:,}")
    print(f"  non-zero (u8!=0):{nz:,}  ({100.0*nz/total:6.3f} %)")
    print(f"  zero    (u8==0): {zero:,}  ({100.0*zero/total:6.3f} %)")
    print(f"  edge   (u8 <{edge_thr:3d}): {edge_dw:,}  "
          f"({100.0*edge_dw/total:6.3f} %)   [dark-on-white]")
    print(f"  bg     (u8 >={edge_thr:3d}): {bg_dw:,}  "
          f"({100.0*bg_dw/total:6.3f} %)")
    print(f"  min / mean / max:  {mn} / {mean:.2f} / {mx}")
    if strength:
        # Same semantics as the cumulative histogram: first sum the pixels
        # in the range, then multiply by ONE strength value taken at the
        # upper bound of the range (= strength of the weakest pixel still
        # counted). NOT per-pixel sum of count*strength.
        per_val = _value_counts(img)
        all_count = int(per_val[:255].sum())                  # u8 in [0,254]
        all_w = all_count * _STRENGTH_LUT[254]
        edge_count = int(per_val[:edge_thr].sum())
        edge_w = edge_count * _STRENGTH_LUT[edge_thr - 1]
        print(f"  weighted total (count[0..254]={all_count:,} * "
              f"strength_cum(254)={_STRENGTH_LUT[254]:.4f}): "
              f"{all_w:,.2f}")
        print(f"  edge mass      (count[0..{edge_thr-1}]={edge_count:,} * "
              f"strength_cum({edge_thr-1})="
              f"{_STRENGTH_LUT[edge_thr-1]:.4f}): "
              f"{edge_w:,.2f}")
    kind = "cumulative " if cumul else ""
    print(f"  {kind}histogram (per-value, empty rows skipped):")
    print(_format_hist(img, strength, cumul))
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path,
                    help="image files or directories")
    ap.add_argument("--edge-thr", type=int, default=128,
                    help="stored u8 < edge_thr counts as edge "
                         "(dark-on-white convention, default 128)")
    ap.add_argument("--strength", action="store_true",
                    help="also report a strength-weighted view: each pixel "
                         "weighted by strength(u8) — 1000 at u8=0, 4 at "
                         "u8=254, 0 at u8=255, exponential in between")
    ap.add_argument("--cumul", action="store_true",
                    help="cumulative histogram: row at value V holds the "
                         "count of all pixels with u8 <= V")
    args = ap.parse_args()

    for p in _iter_inputs(args.paths):
        analyse(p, args.edge_thr, args.strength, args.cumul)
    return 0


if __name__ == "__main__":
    sys.exit(main())
