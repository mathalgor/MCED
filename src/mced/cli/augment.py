#!/usr/bin/env python3
"""Generate offline geometric augmentations for gray and/or mask images.

For each input file we write 27 augmented variants:
  * the 7 non-identity elements of the dihedral group D4 — bit-exact, no
    interpolation: r90, r180, r270, flipH, flipV, trans, atrans
  * 20 nearest-neighbour rotations at multiples of 15 degrees, skipping
    the three already covered by D4 (90/180/270): r15, r30, ..., r345

Why nearest interpolation: applied identically to gray and mask it keeps
every pixel pair aligned, which matters because our loss has no
tolerance band. Multi-Canny re-detection on the rotated RGB would not
give that guarantee (Sobel+NMS on a rotated grid can move edges by 1-2
pixels).

The identity element is NOT written: the original already lives in real/.
Output filenames: ``<stem>__<tag>.png``, e.g. ``cat__r90.png``.

Usage (auto, both sides from mced.toml):

    mced-augment

Usage (override one or both sides explicitly):

    mced-augment --gray <gray_real> <gray_aug> --mask <mask_real> <mask_aug>
    mced-augment --mask <mask_real> <mask_aug>

With no ``--gray`` / ``--mask`` flags the dataset root is read from
``mced.toml`` and the standard paths are used:
``train/gray/real → train/gray/aug`` and
``train/mask/real → train/mask/aug``.

Other options: ``--jobs N`` for multi-core, ``--overwrite`` to replace
existing files (default: skip).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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

# Portrait preset: only flipH and small ±5/±10/±15 rotations. No vertical
# flip, no 90°/180°/270° rotations — those are invalid for upright faces.
PORTRAIT_ANGLES: list[int] = [5, 355, 10, 350, 15, 345]  # ±5, ±10, ±15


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


def build_portrait_transforms() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    ts: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "flipH": lambda a: np.fliplr(a),
    }
    for a in PORTRAIT_ANGLES:
        ts[f"r{a}"] = (lambda ang: (lambda img: rotate_nearest(img, ang)))(a)
    return ts


PORTRAIT_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = build_portrait_transforms()


def transforms_for(preset: str) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    if preset == "d4":
        return D4_TRANSFORMS
    if preset == "portrait":
        return PORTRAIT_TRANSFORMS
    return TRANSFORMS


def list_stems(d: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out[p.stem] = p
    return out


def _process_one_side(
    args_tuple: tuple[str, str, str, bool, str],
) -> tuple[str, int, int, int, float]:
    """Worker: augment one source file into ``out_dir``.
    Returns (stem, wrote, skipped, failed, dt_ms)."""
    src_path, out_dir, stem, overwrite, preset = args_tuple
    t0 = time.perf_counter()
    img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return (stem, 0, 0, 1, (time.perf_counter() - t0) * 1000)
    transforms = transforms_for(preset)
    wrote = skipped = failed = 0
    for tag, fn in transforms.items():
        out_path = Path(out_dir) / f"{stem}__{tag}.png"
        if not overwrite and out_path.exists():
            skipped += 1
            continue
        arr = np.ascontiguousarray(fn(img))
        if not cv2.imwrite(str(out_path), arr, PNG_PARAMS):
            failed += 1
            continue
        wrote += 1
    return (stem, wrote, skipped, failed, (time.perf_counter() - t0) * 1000)


def _run_side(
    label: str, real_dir: Path, aug_dir: Path, overwrite: bool, jobs: int,
    preset: str = "full",
) -> tuple[int, int, int]:
    stems = list_stems(real_dir)
    if not stems:
        print(f"[{label}] no source files in {real_dir}", file=sys.stderr)
        return (0, 0, 1)
    aug_dir.mkdir(parents=True, exist_ok=True)
    n = len(stems)
    n_tx = len(transforms_for(preset))
    work = [(str(stems[s]), str(aug_dir), s, overwrite, preset)
            for s in sorted(stems)]

    wrote = skipped = failed = 0
    t0 = time.perf_counter()
    if jobs <= 1:
        for i, item in enumerate(work, 1):
            stem, w, s, f, dt = _process_one_side(item)
            wrote += w; skipped += s; failed += f
            print(f"[{label}][{i}/{n}] {stem}  wrote={w}/{n_tx}"
                  + (f" skipped={s}" if s else "")
                  + (f" failed={f}" if f else "")
                  + f"  [{dt:.0f} ms]", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_process_one_side, item): i + 1
                    for i, item in enumerate(work)}
            done = 0
            for fut in as_completed(futs):
                done += 1
                stem, w, s, f, dt = fut.result()
                wrote += w; skipped += s; failed += f
                print(f"[{label}][{done}/{n}] {stem}  wrote={w}/{n_tx}"
                      + (f" skipped={s}" if s else "")
                      + (f" failed={f}" if f else "")
                      + f"  [{dt:.0f} ms]", flush=True)
    dt = time.perf_counter() - t0
    print(f"[{label}] Done. wrote={wrote}  skipped={skipped}  errors={failed}  "
          f"sources={n}  total={dt:.2f} s")
    return (wrote, skipped, failed)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gray", nargs=2, metavar=("REAL", "AUG"), type=Path,
                    help="paths for gray side: <real_dir> <aug_dir>")
    ap.add_argument("--mask", nargs=2, metavar=("REAL", "AUG"), type=Path,
                    help="paths for mask side: <real_dir> <aug_dir>")
    ap.add_argument("--jobs", type=int,
                    default=min(8, os.cpu_count() or 1),
                    help="parallel worker processes (default: min(8, cpu_count))")
    ap.add_argument("--overwrite", action="store_true",
                    help="overwrite existing files in aug dirs (default: skip)")
    ap.add_argument("--preset", choices=["full", "d4", "portrait"],
                    default="full",
                    help="transform preset: 'full' = 7 D4 + 20 15° rotations "
                         "(27 total, default); 'd4' = 7 bit-exact D4 only; "
                         "'portrait' = flipH + ±5/±10/±15 rotations (7 total) "
                         "— no vertical flip, no 90/180/270, suitable for "
                         "upright faces")
    ap.add_argument("--only-d4", action="store_true",
                    help="deprecated alias for --preset d4")
    ap.add_argument("--auto-gray", action="store_true",
                    help="use train/gray/{real,aug} from mced.toml for "
                         "the gray side (no need to type paths)")
    ap.add_argument("--auto-mask", action="store_true",
                    help="use train/mask/{real,aug} from mced.toml for "
                         "the mask side")
    args = ap.parse_args()

    if args.only_d4:
        if args.preset != "full":
            ap.error("pass either --preset or --only-d4, not both")
        args.preset = "d4"

    # --auto-* flags resolve to the standard layout from mced.toml. If
    # called bare (no --gray/--mask/--auto-*), behave as full auto on
    # both sides for backward compatibility.
    if args.auto_gray or args.auto_mask or (not args.gray and not args.mask):
        full_auto = not args.gray and not args.mask and not args.auto_gray and not args.auto_mask
        if args.auto_gray and args.gray:
            ap.error("pass either --gray REAL AUG or --auto-gray, not both")
        if args.auto_mask and args.mask:
            ap.error("pass either --mask REAL AUG or --auto-mask, not both")
        from mced.config import load_dataset_paths
        ds = load_dataset_paths()
        if args.auto_gray or full_auto:
            args.gray = [ds.train_gray_real, ds.train_gray_aug]
            print(f"[auto] gray: {args.gray[0]} -> {args.gray[1]}")
        if args.auto_mask or full_auto:
            args.mask = [ds.train_mask_real, ds.train_mask_aug]
            print(f"[auto] mask: {args.mask[0]} -> {args.mask[1]}")

    overall_fail = 0
    if args.gray:
        gr, ga = args.gray
        if not gr.is_dir():
            print(f"--gray real dir does not exist: {gr}", file=sys.stderr)
            return 1
        _, _, f = _run_side("gray", gr, ga, args.overwrite, args.jobs,
                            preset=args.preset)
        overall_fail += f
    if args.mask:
        mr, ma = args.mask
        if not mr.is_dir():
            print(f"--mask real dir does not exist: {mr}", file=sys.stderr)
            return 1
        _, _, f = _run_side("mask", mr, ma, args.overwrite, args.jobs,
                            preset=args.preset)
        overall_fail += f

    return 0 if overall_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
