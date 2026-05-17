#!/usr/bin/env python3
"""Precompute 4-connected segments for paired (gray, mask) images.

For each ``<gray_dir>/<stem>.png`` we write ``<gray_dir>/<stem>.seg.npz``
containing:

  * ``labels``  : ``(H, W)`` int32, 0=bg, 1..N=segment IDs
  * ``sizes``   : ``(N,)`` int64, pixel count per segment
  * ``extents`` : ``(N,)`` int64, bbox area per segment
  * ``target_means`` : ``(N,)`` float32, mean target value per segment
                       (target is read from the paired mask, edge=1 convention)

Used by `mced-train` (touching-segment loss) and `mced-infer` (segment
post-processing) to skip the per-call flood-fill.

Usage:

    mced-precompute-segments <gray_dir> <mask_dir>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from mced.loss import compute_segments
import torch

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _paired_stems(gray_dir: Path, mask_dir: Path) -> list[str]:
    g = {p.stem for p in gray_dir.iterdir()
         if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    m = {p.stem for p in mask_dir.iterdir()
         if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    return sorted(g & m)


def _read_dark_on_white(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"cannot read: {path}")
    return img


def _find(d: Path, stem: str) -> Path:
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        p = d / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no image with stem {stem} in {d}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gray_dir", type=Path)
    ap.add_argument("mask_dir", type=Path)
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute existing .seg.npz files (default: skip)")
    args = ap.parse_args()

    for d in (args.gray_dir, args.mask_dir):
        if not d.is_dir():
            print(f"not a directory: {d}", file=sys.stderr)
            return 1

    stems = _paired_stems(args.gray_dir, args.mask_dir)
    if not stems:
        print("no paired files found", file=sys.stderr)
        return 1

    ok = skip = fail = 0
    n = len(stems)
    t_all = time.perf_counter()
    for i, stem in enumerate(stems, 1):
        out = args.gray_dir / f"{stem}.seg.npz"
        if out.exists() and not args.overwrite:
            skip += 1
            continue
        t = time.perf_counter()
        try:
            gray_u8 = _read_dark_on_white(_find(args.gray_dir, stem))
            mask_u8 = _read_dark_on_white(_find(args.mask_dir, stem))
            if gray_u8.shape != mask_u8.shape:
                print(f"[skip] shape mismatch {stem}: "
                      f"gray={gray_u8.shape} mask={mask_u8.shape}",
                      file=sys.stderr)
                fail += 1
                continue
            # Edge=1 convention (matches MCEDDataset).
            gray01 = (255.0 - gray_u8.astype(np.float32)) / 255.0
            target01 = (255.0 - mask_u8.astype(np.float32)) / 255.0
            labels_t, sizes_t, extents_t = compute_segments(torch.from_numpy(gray01))
            labels = labels_t.numpy().astype(np.int32)
            sizes = sizes_t.numpy()
            extents = extents_t.numpy()

            N = int(sizes.size)
            target_means = np.zeros(N, dtype=np.float32)
            if N > 0:
                flat_l = labels.ravel()
                flat_t = target01.ravel()
                mask_seg = flat_l > 0
                idx = flat_l[mask_seg] - 1
                sums = np.bincount(idx, weights=flat_t[mask_seg], minlength=N)
                counts = np.bincount(idx, minlength=N).astype(np.float32)
                target_means = (sums / np.maximum(counts, 1)).astype(np.float32)

            np.savez_compressed(
                out, labels=labels, sizes=sizes, extents=extents,
                target_means=target_means)
            dt = (time.perf_counter() - t) * 1000
            print(f"[{i}/{n}] {stem}  N={N}  [{dt:.0f} ms]", flush=True)
            ok += 1
        except Exception as e:
            print(f"[fail] {stem}: {e}", file=sys.stderr)
            fail += 1

    total = time.perf_counter() - t_all
    print(f"Done. wrote={ok}  skipped={skip}  errors={fail}  "
          f"total={total:.2f} s")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
