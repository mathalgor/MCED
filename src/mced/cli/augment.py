#!/usr/bin/env python3
"""Generate offline geometric augmentations for paired (gray, mask) images.

For each filename present in BOTH <gray_real> and <mask_real> we write:

  * the 7 non-identity elements of the dihedral group D4 — bit-exact, no
    interpolation: r90, r180, r270, flipH, flipV, trans, atrans
  * 20 nearest-neighbour rotations at multiples of 15 degrees, skipping
    the three already covered by D4 (90/180/270): r15, r30, ..., r345

Why nearest on BOTH gray and mask: with the same operator on both members
of the pair, every gray pixel that corresponded to a mask pixel before
the rotation still does after. Multi-Canny re-detection on the rotated
RGB would not give that guarantee (Sobel+NMS on a rotated grid can move
edges by 1-2 pixels), and our loss has no tolerance band.

The identity element is NOT written: the original already lives in real/.
Output filenames: ``<stem>__<tag>.png``, e.g. ``cat__r90.png``,
``cat__r15.png``, ``cat__flipH.png``.

Usage:

    mced-augment <gray_real> <mask_real> <gray_aug> <mask_aug>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 7]

# Background value for both gray and mask in the "dark-on-white" convention.
BG_VALUE = 255


# D4 \ {e} — seven bit-exact transforms. Same op applied to gray and mask.
D4_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "r90":   lambda a: np.rot90(a, k=1),
    "r180":  lambda a: np.rot90(a, k=2),
    "r270":  lambda a: np.rot90(a, k=3),
    "flipH": lambda a: np.fliplr(a),
    "flipV": lambda a: np.flipud(a),
    "trans": lambda a: a.T,
    "atrans": lambda a: np.rot90(a, k=2).T,
}

# 15-degree rotations excluding the three D4 angles (90/180/270).
ROT_ANGLES: list[int] = [a for a in range(15, 360, 15) if a % 90 != 0]


def rotate_nearest(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate around centre with nearest-neighbour interpolation,
    expanding the canvas to the new bounding box, filling new area with
    BG_VALUE (white = no edge)."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    cos_a = abs(M[0, 0]); sin_a = abs(M[0, 1])
    new_w = int(round(h * sin_a + w * cos_a))
    new_h = int(round(h * cos_a + w * sin_a))
    M[0, 2] += (new_w / 2.0) - (w / 2.0)
    M[1, 2] += (new_h / 2.0) - (h / 2.0)
    return cv2.warpAffine(
        img, M, (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=BG_VALUE,
    )


def build_transforms() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    ts: dict[str, Callable[[np.ndarray], np.ndarray]] = dict(D4_TRANSFORMS)
    for a in ROT_ANGLES:
        ts[f"r{a}"] = (lambda ang: (lambda img: rotate_nearest(img, ang)))(a)
    return ts


TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = build_transforms()


def list_stems(d: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out[p.stem] = p
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gray_real", type=Path)
    ap.add_argument("mask_real", type=Path)
    ap.add_argument("gray_aug",  type=Path)
    ap.add_argument("mask_aug",  type=Path)
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite existing files in aug dirs (default: skip)")
    args = ap.parse_args()

    for d in (args.gray_real, args.mask_real):
        if not d.is_dir():
            print(f"not a directory: {d}", file=sys.stderr)
            return 1
    args.gray_aug.mkdir(parents=True, exist_ok=True)
    args.mask_aug.mkdir(parents=True, exist_ok=True)

    gray_stems = list_stems(args.gray_real)
    mask_stems = list_stems(args.mask_real)
    paired = sorted(set(gray_stems) & set(mask_stems))
    only_gray = sorted(set(gray_stems) - set(mask_stems))
    only_mask = sorted(set(mask_stems) - set(gray_stems))
    if only_gray:
        print(f"[warn] {len(only_gray)} gray without mask: {only_gray[:5]}...",
              file=sys.stderr)
    if only_mask:
        print(f"[warn] {len(only_mask)} mask without gray: {only_mask[:5]}...",
              file=sys.stderr)
    if not paired:
        print("no paired files found", file=sys.stderr)
        return 1

    ok = skip = fail = 0
    n_pairs = len(paired)
    n_tx = len(TRANSFORMS)
    t0 = time.perf_counter()
    for i, stem in enumerate(paired, 1):
        t_pair = time.perf_counter()
        g = cv2.imread(str(gray_stems[stem]), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(mask_stems[stem]), cv2.IMREAD_GRAYSCALE)
        if g is None or m is None:
            print(f"[skip] failed to read {stem}", file=sys.stderr)
            fail += 1
            continue
        if g.shape != m.shape:
            print(f"[skip] shape mismatch for {stem}: gray={g.shape} mask={m.shape}",
                  file=sys.stderr)
            fail += 1
            continue
        pair_ok = pair_skip = 0
        for tag, fn in TRANSFORMS.items():
            gp = args.gray_aug / f"{stem}__{tag}.png"
            mp = args.mask_aug / f"{stem}__{tag}.png"
            if not args.overwrite and gp.exists() and mp.exists():
                skip += 1
                pair_skip += 1
                continue
            ga = np.ascontiguousarray(fn(g))
            ma = np.ascontiguousarray(fn(m))
            if not cv2.imwrite(str(gp), ga, PNG_PARAMS):
                print(f"[fail] write: {gp}", file=sys.stderr); fail += 1; continue
            if not cv2.imwrite(str(mp), ma, PNG_PARAMS):
                print(f"[fail] write: {mp}", file=sys.stderr); fail += 1; continue
            ok += 1
            pair_ok += 1
        dt_pair = (time.perf_counter() - t_pair) * 1000
        print(f"[{i}/{n_pairs}] {stem}  wrote={pair_ok}/{n_tx}"
              + (f" skipped={pair_skip}" if pair_skip else "")
              + f"  [{dt_pair:.0f} ms]", flush=True)

    dt = time.perf_counter() - t0
    print(f"Done. wrote={ok}  skipped={skip}  errors={fail}  "
          f"pairs={n_pairs}  total={dt:.2f} s")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
