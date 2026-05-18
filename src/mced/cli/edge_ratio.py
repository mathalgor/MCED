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
import numpy as np
import torch

from mced.loss import compute_segments

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("gray_dir", type=Path, nargs="?",
                    help="(optional) override gray dir; default: "
                         "train/gray/real from mced.toml")
    ap.add_argument("mask_dir", type=Path, nargs="?",
                    help="(optional) override mask dir; default: "
                         "train/mask/real from mced.toml")
    ap.add_argument("--mask-thr", type=int, default=128,
                    help="dark threshold for the mask: a pixel counts as "
                         "edge if its stored value is < this (default 128)")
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

    total_edge = total_bg_in_gray = total_outside_gray = 0
    seg_edge_count = seg_bg_count = 0
    seg_edge_extent = seg_bg_extent = 0
    # Strength-weighted masses for --strength-weighted training mode.
    # Each accumulates sum-of-weights over the relevant class:
    #   bg_mass_X  = sum( over_pw_X(g) )  over bg pixels  (target=0, in gray)
    #   edge_mass_X = sum( under_pw_X(g) ) over edge pixels (target=1)
    bg_mass_lin = edge_mass_lin = 0.0
    # Per-K accumulators for inverse shape (K = power exponent).
    # Linear shape doesn't need per-K accumulators because for typical
    # K the natural edge_weight barely changes; inverse is the
    # interesting one where mass changes dramatically with K.
    bg_mass_inv = edge_mass_inv = 0.0
    bg_mass_inv15 = edge_mass_inv15 = 0.0
    bg_mass_inv2 = edge_mass_inv2 = 0.0
    EPS_INV = 0.05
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

        # Strength weighting masses (edge=1 tensor convention).
        # Compute over IN-GRAY only — matches --gate-by-gray training.
        g_t = ((255.0 - g.astype(np.float32)) / 255.0)[in_gray]
        e_t = edge[in_gray]
        # linear: over_pw=(1-g), under_pw=g
        bg_mass_lin += float(((1.0 - g_t) * (~e_t)).sum())
        edge_mass_lin += float((g_t * e_t).sum())
        # inverse^K: over_pw = 1/(g+eps)^K, under_pw = 1/(1-g+eps)^K
        inv_over = 1.0 / (g_t + EPS_INV)
        inv_under = 1.0 / (1.0 - g_t + EPS_INV)
        bg_mass_inv += float((inv_over * (~e_t)).sum())
        edge_mass_inv += float((inv_under * e_t).sum())
        bg_mass_inv15 += float((inv_over**1.5 * (~e_t)).sum())
        edge_mass_inv15 += float((inv_under**1.5 * e_t).sum())
        bg_mass_inv2 += float((inv_over**2 * (~e_t)).sum())
        edge_mass_inv2 += float((inv_under**2 * e_t).sum())

        # Segment-level stats: per-segment classification by target_mean > 0.5.
        gray01 = (255.0 - g.astype(np.float32)) / 255.0
        target01 = (255.0 - m.astype(np.float32)) / 255.0
        labels_t, sizes_t, extents_t = compute_segments(torch.from_numpy(gray01))
        labels = labels_t.numpy()
        sizes = sizes_t.numpy()
        extents = extents_t.numpy()
        N = int(sizes.size)
        if N > 0:
            flat_l = labels.ravel()
            flat_t = target01.ravel()
            mask_seg = flat_l > 0
            idx = flat_l[mask_seg] - 1
            sums = np.bincount(idx, weights=flat_t[mask_seg], minlength=N)
            counts = np.bincount(idx, minlength=N).astype(np.float32)
            tmeans = sums / np.maximum(counts, 1)
            is_edge_seg = tmeans > 0.5
            seg_edge_count += int(sizes[is_edge_seg].sum())
            seg_bg_count += int(sizes[~is_edge_seg].sum())
            seg_edge_extent += int(extents[is_edge_seg].sum())
            seg_bg_extent += int(extents[~is_edge_seg].sum())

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
    print("--- pixel loss with --gate-by-gray ---")
    print(f"  natural edge_weight (e/bg pixels in gray): {natural_ew:.3f}")
    print(f"  suggested sweep: "
          f"{suggested_low:.2f}, {(suggested_low+suggested_high)/2:.2f}, "
          f"{suggested_high:.2f}")

    print()
    print("--- segment-count balanced ---")
    if seg_bg_count > 0:
        sc_ew = seg_edge_count / seg_bg_count
        print(f"  natural edge_weight (sum_sizes_edge / sum_sizes_bg): {sc_ew:.3f}")
        print(f"  suggested sweep: {sc_ew:.2f}, {sc_ew*1.3:.2f}, {sc_ew*1.6:.2f}")
    else:
        print("  no bg segments — every gray segment is selected as edge")

    print()
    print("--- segment-extent balanced ---")
    if seg_bg_extent > 0:
        se_ew = seg_edge_extent / seg_bg_extent
        print(f"  natural edge_weight (sum_extents_edge / sum_extents_bg): {se_ew:.3f}")
        print(f"  suggested sweep: {se_ew:.2f}, {se_ew*1.3:.2f}, {se_ew*1.6:.2f}")
    else:
        print("  no bg segments — every gray segment is selected as edge")

    print()
    print("--- pixel + --strength-weighted --strength-shape linear (gated) ---")
    if bg_mass_lin > 0:
        ew_lin = edge_mass_lin / bg_mass_lin
        print(f"  natural edge_weight (edge_mass / bg_mass): {ew_lin:.3f}")
        print(f"  suggested sweep: {ew_lin:.2f}, {ew_lin*1.3:.2f}, {ew_lin*1.6:.2f}")
    else:
        print("  no bg mass — every in-gray pixel is in the outline")

    print()
    print("--- pixel + --strength-weighted --strength-shape inverse (gated) ---")
    if bg_mass_inv > 0:
        for K, bg_m, edge_m in [(1.0, bg_mass_inv, edge_mass_inv),
                                (1.5, bg_mass_inv15, edge_mass_inv15),
                                (2.0, bg_mass_inv2, edge_mass_inv2)]:
            ew = edge_m / max(bg_m, 1e-12)
            print(f"  K={K}  natural edge_weight: {ew:.5f}  "
                  f"sweep: {ew:.4f}, {ew*1.3:.4f}, {ew*1.6:.4f}")
        print(f"  note: max per-pixel weight grows as 20^K — 20 at K=1, "
              f"~90 at K=1.5, 400 at K=2. Natural edge_weight scales down "
              f"correspondingly because bg_mass picks up much more from "
              f"weak/bg pixels than edge_mass picks up from strong edges.")
    else:
        print("  no bg mass — every in-gray pixel is in the outline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
