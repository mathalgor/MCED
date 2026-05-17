#!/usr/bin/env python3
"""Generate multi-Canny gray maps from a folder of RGB images.

Mirrors the CLI of the C++ reference `toMultiCanny`:

    gen_gray.py <in_dir> <out_dir> [--invert]

Reads every image in <in_dir> (png/jpg/jpeg/bmp/tif/tiff), runs the
nanobind multi-Canny binding, and writes <stem>.png into <out_dir>.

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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("in_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--invert", action="store_true",
                    help="bright lines on black (default: dark on white)")
    args = ap.parse_args()

    if not args.in_dir.is_dir():
        print(f"in_dir is not a directory: {args.in_dir}", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ok = fail = 0
    t0 = time.perf_counter()
    for src in iter_images(args.in_dir):
        dst = args.out_dir / (src.stem + ".png")
        t_one = time.perf_counter()
        success = process_one(src, dst, args.invert)
        dt = (time.perf_counter() - t_one) * 1000
        if success:
            ok += 1
            print(f"{src.name} -> {dst.name}  [{dt:.0f} ms]")
        else:
            fail += 1
    total = time.perf_counter() - t0
    print(f"Done. OK: {ok}, errors: {fail}  total={total:.2f} s")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
