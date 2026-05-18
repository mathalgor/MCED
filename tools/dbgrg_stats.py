#!/usr/bin/env python3
"""Histogram model vs target decisions from .dbgrg.png + a target outline.

The ``.dbgrg.png`` produced by ``mced-infer --debug-rg`` packs two
signals per pixel:

    R = (1 - segment_mean_prob) * 255         (low R = model confident edge)
    G = multi-Canny gray level u8             (low G = strong edge in input)

Together with a paired **target outline** (dark-on-white), each pixel
falls into one of four cases (model decision derived from R against
``--pred-thr``; target from --edge-thr):

    matched_edge  =  pred_edge AND target_edge
    matched_bg    = ~pred_edge AND ~target_edge
    added         =  pred_edge AND ~target_edge   (false positive)
    removed       = ~pred_edge AND  target_edge   (false negative)

For each non-bg case we report two 1-D histograms:

  * by G level (= segment strength) — the curve that drives --strength-ratio
  * by R value (= 1 - model conf)   — how confident the model was

Empty rows are skipped. With --bins you can aggregate the 256 levels
into coarser buckets (must divide 256).

Usage:

    python tools/dbgrg_stats.py <dbgrg> <target> [--pred-thr 128]
        [--edge-thr 128] [--bins 16]

Either pair of files, or two matching directories (paired by stem).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _iter_pairs(dbg: Path, tgt: Path):
    if dbg.is_file() and tgt.is_file():
        yield dbg, tgt
        return
    if not dbg.is_dir() or not tgt.is_dir():
        print("dbg and target must both be files or both dirs",
              file=sys.stderr)
        return
    for f in sorted(dbg.iterdir()):
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
            continue
        # strip ".dbgrg" trailing suffix on the stem so the target can be
        # plain "<stem>.png"
        stem = f.stem
        if stem.endswith(".dbgrg"):
            stem = stem[: -len(".dbgrg")]
        cand = [tgt / f"{stem}{ext}" for ext in IMAGE_EXTS]
        t = next((p for p in cand if p.exists()), None)
        if t is None:
            print(f"[skip] no target for {f.name}", file=sys.stderr)
            continue
        yield f, t


def _bucket(counts_256: np.ndarray, bins: int) -> tuple[np.ndarray, int]:
    """Aggregate a length-256 count array into `bins` equal buckets."""
    if bins == 256:
        return counts_256, 1
    if 256 % bins != 0:
        raise ValueError(f"--bins must divide 256 (got {bins})")
    bs = 256 // bins
    return counts_256.reshape(bins, bs).sum(axis=1), bs


def _print_hist(title: str, counts_256: np.ndarray, total: int,
                bins: int) -> None:
    """Bucketed histogram for the case `title`."""
    if total == 0:
        print(f"  {title}: (empty)")
        return
    bucketed, bs = _bucket(counts_256.astype(np.int64), bins)
    peak = max(int(bucketed.max()), 1)
    width = 36
    print(f"  {title}  (total={total:,})")
    for i, c in enumerate(bucketed):
        c = int(c)
        if c == 0:
            continue
        lo, hi = i * bs, (i + 1) * bs
        pct = 100.0 * c / total
        bar = "#" * int(round(width * c / peak))
        print(f"    [{lo:3d},{hi:3d}) {c:10,d}  {pct:6.3f}%  {bar}")


def analyse(dbg_path: Path, tgt_path: Path,
            pred_thr: int, edge_thr: int, bins: int) -> None:
    img = cv2.imread(str(dbg_path), cv2.IMREAD_COLOR)
    tgt = cv2.imread(str(tgt_path), cv2.IMREAD_GRAYSCALE)
    if img is None or tgt is None:
        print(f"[skip] cannot read {dbg_path.name} / {tgt_path.name}",
              file=sys.stderr)
        return
    # cv2 loads BGR
    B = img[..., 0]; G = img[..., 1]; R = img[..., 2]
    if R.shape != tgt.shape:
        print(f"[skip] shape mismatch {dbg_path.name}: "
              f"dbgrg={R.shape} target={tgt.shape}", file=sys.stderr)
        return

    pred_edge = R < pred_thr             # low R = high model confidence
    target_edge = tgt < edge_thr         # dark = target edge

    matched_edge = pred_edge & target_edge
    added        = pred_edge & ~target_edge   # FP
    removed      = ~pred_edge & target_edge   # FN
    matched_bg   = ~pred_edge & ~target_edge

    n_total = int(R.size)
    n_me = int(matched_edge.sum())
    n_ad = int(added.sum())
    n_re = int(removed.sum())
    n_mb = int(matched_bg.sum())
    union = n_me + n_ad + n_re
    wrong = n_ad + n_re
    loss = wrong / union if union > 0 else 0.0

    print(f"== {dbg_path.name}  vs  {tgt_path.name}  "
          f"({R.shape[1]}x{R.shape[0]}) ==")
    print(f"  total px:        {n_total:,}")
    print(f"  matched edge:    {n_me:,}  ({100*n_me/n_total:6.3f} %)")
    print(f"  added (FP):      {n_ad:,}  ({100*n_ad/n_total:6.3f} %)")
    print(f"  removed (FN):    {n_re:,}  ({100*n_re/n_total:6.3f} %)")
    print(f"  matched bg:      {n_mb:,}  ({100*n_mb/n_total:6.3f} %)")
    print(f"  union={union:,}  wrong={wrong:,}  loss=wrong/union={loss:.4f}")
    print()

    # G histograms — the ones that calibrate --strength-ratio
    print("  -- by G (multi-Canny gray level; low = strong edge) --")
    for name, mask, count in [
        ("matched_edge", matched_edge, n_me),
        ("added (FP)",   added,        n_ad),
        ("removed (FN)", removed,      n_re),
    ]:
        if count == 0:
            print(f"  {name}: (empty)")
            continue
        h = np.bincount(G[mask].ravel(), minlength=256)
        _print_hist(name, h, count, bins)
    print()

    # R histograms — how confident the model was, per case
    print("  -- by R (1 - model confidence; low R = high prob) --")
    for name, mask, count in [
        ("matched_edge", matched_edge, n_me),
        ("added (FP)",   added,        n_ad),
        ("removed (FN)", removed,      n_re),
    ]:
        if count == 0:
            continue
        h = np.bincount(R[mask].ravel(), minlength=256)
        _print_hist(name, h, count, bins)
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dbgrg", type=Path,
                    help=".dbgrg.png file or directory (from mced-infer --debug-rg)")
    ap.add_argument("target", type=Path,
                    help="target outline file or directory (dark-on-white)")
    ap.add_argument("--pred-thr", type=int, default=128,
                    help="model decision: R < pred_thr counts as edge "
                         "(default 128 → prob > 0.5)")
    ap.add_argument("--edge-thr", type=int, default=128,
                    help="target: u8 < edge_thr counts as edge (default 128)")
    ap.add_argument("--bins", type=int, default=16,
                    help="histogram buckets, must divide 256 (default 16). "
                         "Use 256 for per-value rows")
    args = ap.parse_args()

    if 256 % args.bins != 0:
        print(f"--bins must divide 256 (got {args.bins})", file=sys.stderr)
        return 1

    n = 0
    for dbg, tgt in _iter_pairs(args.dbgrg, args.target):
        analyse(dbg, tgt, args.pred_thr, args.edge_thr, args.bins)
        n += 1
    if n == 0:
        print("no pairs analysed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
