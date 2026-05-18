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
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch

from mced.loss import compute_segments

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


def _compute_one(
    job: tuple[str, str, str],
) -> tuple[str, int, str | None, float]:
    """Worker: precompute one (gray, mask) pair. Returns (stem, N, error, dt_ms)."""
    gray_path, mask_path, out_path = job
    t = time.perf_counter()
    try:
        gray_u8 = cv2.imread(gray_path, cv2.IMREAD_GRAYSCALE)
        mask_u8 = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if gray_u8 is None or mask_u8 is None:
            return (Path(gray_path).stem, 0, "read fail",
                    (time.perf_counter() - t) * 1000)
        if gray_u8.shape != mask_u8.shape:
            return (Path(gray_path).stem, 0,
                    f"shape mismatch gray={gray_u8.shape} mask={mask_u8.shape}",
                    (time.perf_counter() - t) * 1000)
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
            out_path, labels=labels, sizes=sizes, extents=extents,
            target_means=target_means)
        return (Path(gray_path).stem, N, None, (time.perf_counter() - t) * 1000)
    except Exception as e:
        return (Path(gray_path).stem, 0, repr(e),
                (time.perf_counter() - t) * 1000)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gray_dir", type=Path, nargs="?",
                    help="(optional) override gray dir; default: "
                         "train/gray/real from mced.toml")
    ap.add_argument("mask_dir", type=Path, nargs="?",
                    help="(optional) override mask dir; default: "
                         "train/mask/real from mced.toml")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute existing .seg.npz files (default: skip)")
    ap.add_argument("--jobs", type=int,
                    default=min(8, os.cpu_count() or 1),
                    help="parallel worker processes (default: min(8, cpu_count))")
    args = ap.parse_args()

    if args.gray_dir is None and args.mask_dir is None:
        from mced.config import load_dataset_paths
        ds = load_dataset_paths()
        args.gray_dir = ds.train_gray_real
        args.mask_dir = ds.train_mask_real
        print(f"[auto] gray: {args.gray_dir}")
        print(f"[auto] mask: {args.mask_dir}")
    elif args.gray_dir is None or args.mask_dir is None:
        ap.error("provide both gray_dir and mask_dir (or neither, to "
                 "read from mced.toml)")

    for d in (args.gray_dir, args.mask_dir):
        if not d.is_dir():
            print(f"not a directory: {d}", file=sys.stderr)
            return 1

    stems = _paired_stems(args.gray_dir, args.mask_dir)
    if not stems:
        print("no paired files found", file=sys.stderr)
        return 1

    jobs = []
    skip = 0
    for stem in stems:
        out = args.gray_dir / f"{stem}.seg.npz"
        if out.exists() and not args.overwrite:
            skip += 1
            continue
        jobs.append((str(_find(args.gray_dir, stem)),
                     str(_find(args.mask_dir, stem)),
                     str(out)))

    n = len(jobs)
    n_total = len(stems)
    ok = fail = 0
    t_all = time.perf_counter()
    if n == 0:
        print(f"Nothing to do. all {n_total} already cached "
              f"(use --overwrite to recompute)")
        return 0

    if args.jobs <= 1:
        for i, job in enumerate(jobs, 1):
            stem, N, err, dt = _compute_one(job)
            if err is None:
                ok += 1
                print(f"[{i}/{n}] {stem}  N={N}  [{dt:.0f} ms]", flush=True)
            else:
                fail += 1
                print(f"[fail] {stem}: {err}", file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(_compute_one, j): i + 1
                    for i, j in enumerate(jobs)}
            done = 0
            for fut in as_completed(futs):
                done += 1
                stem, N, err, dt = fut.result()
                if err is None:
                    ok += 1
                    print(f"[{done}/{n}] {stem}  N={N}  [{dt:.0f} ms]",
                          flush=True)
                else:
                    fail += 1
                    print(f"[fail] {stem}: {err}", file=sys.stderr)

    total = time.perf_counter() - t_all
    print(f"Done. wrote={ok}  skipped={skip}  errors={fail}  "
          f"jobs={n}  workers={args.jobs}  total={total:.2f} s")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
