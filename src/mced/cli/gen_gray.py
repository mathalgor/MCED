#!/usr/bin/env python3
"""Generate multi-Canny gray maps from a folder of RGB images.

Two modes:

  * **Auto** (no positional args): reads the dataset root from
    ``mced.toml`` and processes both standard splits —
    ``<root>/train/rgb`` → ``<root>/train/gray/real`` and (if present)
    ``<root>/test/rgb`` → ``<root>/test/gray``.
  * **Manual**: ``mced-gen-gray <in_dir> <out_dir>`` works as before.

Reads every image in the input dir (png/jpg/jpeg/bmp/tif/tiff), runs
the nanobind multi-Canny binding, and writes ``<stem>.png`` into the
output dir.

Default output: dark lines on white background.
With --invert  : bright lines on black background.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import mced
from mced.config import load_dataset_paths

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 7]


def iter_images(in_dir: Path):
    for p in sorted(in_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def process_one(in_path: Path, out_path: Path, invert: bool) -> bool:
    img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[skip] failed to read: {in_path}", file=sys.stderr)
        return False
    out = np.asarray(mced.multi_canny(img, invert=invert))
    if not cv2.imwrite(str(out_path), out, PNG_PARAMS):
        print(f"[fail] write: {out_path}", file=sys.stderr)
        return False
    return True


def _process_dir(in_dir: Path, out_dir: Path, invert: bool) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    for src in iter_images(in_dir):
        dst = out_dir / (src.stem + ".png")
        t_one = time.perf_counter()
        success = process_one(src, dst, invert)
        dt = (time.perf_counter() - t_one) * 1000
        if success:
            ok += 1
            print(f"{src.name} -> {dst.name}  [{dt:.0f} ms]")
        else:
            fail += 1
    return ok, fail


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("in_dir", type=Path, nargs="?",
                    help="(optional) override input dir; if omitted, "
                         "processes train/rgb and test/rgb from mced.toml")
    ap.add_argument("out_dir", type=Path, nargs="?",
                    help="(optional) override output dir; required if "
                         "in_dir is given")
    ap.add_argument("--invert", action="store_true",
                    help="bright lines on black (default: dark on white)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ok = fail = 0

    if args.in_dir is None and args.out_dir is None:
        ds = load_dataset_paths()
        jobs: list[tuple[str, Path, Path]] = []
        if ds.train_rgb.is_dir():
            jobs.append(("train", ds.train_rgb, ds.train_gray_real))
        if ds.test_rgb.is_dir():
            jobs.append(("test", ds.test_rgb, ds.test_gray))
        if not jobs:
            print(f"no train/rgb or test/rgb under {ds.root}", file=sys.stderr)
            return 1
        for label, src_d, dst_d in jobs:
            print(f"[{label}] {src_d} -> {dst_d}")
            o, f = _process_dir(src_d, dst_d, args.invert)
            ok += o; fail += f
    elif args.in_dir is not None and args.out_dir is not None:
        if not args.in_dir.is_dir():
            print(f"in_dir is not a directory: {args.in_dir}", file=sys.stderr)
            return 1
        ok, fail = _process_dir(args.in_dir, args.out_dir, args.invert)
    else:
        ap.error("in_dir and out_dir must be given together (or neither, "
                 "to read from mced.toml)")

    total = time.perf_counter() - t0
    print(f"Done. OK: {ok}, errors: {fail}  total={total:.2f} s")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
