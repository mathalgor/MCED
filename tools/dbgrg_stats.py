#!/usr/bin/env python3
"""Inspect .dbgrg.png files produced by ``mced-infer --debug-rg``.

The ``.dbgrg.png`` packs two signals per pixel:

    R = (1 - segment_mean_prob) * 255         (low R = model confident edge)
    G = multi-Canny gray level u8             (low G = strong edge in input)

Two reporting modes (pick one or both — defaults to ``--levels``):

  --levels      For each G level (0..254, skipping 255=bg) report the
                number of 4-conn segments, total pixel count, and the
                mean prob (= 1 - mean R / 255) over those pixels.
                Reads the .dbgrg.png alone; target NOT needed.

  --levels-need Like --levels, but also adds per-level optimal-decision
                columns derived from the target outline:
                  * opt_B = per-segment majority-vote optimum: fraction
                            of pixels at this level that the BEST per-
                            segment commit policy would include, in [0,1]
                  * opt_C = optimal per-level threshold for prob: the
                            cutoff that, when applied to the segment
                            probs at this level (include if prob > thr),
                            minimises FP+FN inside the level
                  * diff  = opt_C - mean_prob
                  * rel   = diff / mean_prob

  --histograms  Combine .dbgrg.png with a target outline and bucket
                each pixel into matched_edge / added (FP) / removed (FN)
                / matched_bg, then 1-D histograms by G and by R.

Usage:

    python tools/dbgrg_stats.py <dbgrg> [target]
        [--levels | --levels-need | --histograms]
        [--pred-thr 128] [--edge-thr 128] [--bins 16]

``target`` may be omitted only in --levels mode. Both args can be files
or matching directories (paired by stem; trailing ``.dbgrg`` stripped).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _iter_files(dbg: Path):
    if dbg.is_file():
        yield dbg
        return
    if not dbg.is_dir():
        print(f"dbgrg is not a file or dir: {dbg}", file=sys.stderr)
        return
    for f in sorted(dbg.iterdir()):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
            yield f


def _find_target(dbg_file: Path, tgt: Path) -> Path | None:
    if tgt.is_file():
        return tgt
    if not tgt.is_dir():
        return None
    stem = dbg_file.stem
    if stem.endswith(".dbgrg"):
        stem = stem[: -len(".dbgrg")]
    for ext in IMAGE_EXTS:
        cand = tgt / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


# ---------------------------------------------------------------------------
# --histograms (legacy mode)
# ---------------------------------------------------------------------------

def _bucket(counts_256: np.ndarray, bins: int) -> tuple[np.ndarray, int]:
    if bins == 256:
        return counts_256, 1
    if 256 % bins != 0:
        raise ValueError(f"--bins must divide 256 (got {bins})")
    bs = 256 // bins
    return counts_256.reshape(bins, bs).sum(axis=1), bs


def _print_hist(title: str, counts_256: np.ndarray, total: int,
                bins: int) -> None:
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


def histograms_view(dbg_path: Path, tgt_path: Path,
                    pred_thr: int, edge_thr: int, bins: int) -> None:
    img = cv2.imread(str(dbg_path), cv2.IMREAD_COLOR)
    tgt = cv2.imread(str(tgt_path), cv2.IMREAD_GRAYSCALE)
    if img is None or tgt is None:
        print(f"[skip] cannot read {dbg_path.name} / {tgt_path.name}",
              file=sys.stderr)
        return
    G = img[..., 1]; R = img[..., 2]
    if R.shape != tgt.shape:
        print(f"[skip] shape mismatch {dbg_path.name}: "
              f"dbgrg={R.shape} target={tgt.shape}", file=sys.stderr)
        return

    pred_edge = R < pred_thr
    target_edge = tgt < edge_thr
    matched_edge = pred_edge & target_edge
    added        = pred_edge & ~target_edge
    removed      = ~pred_edge & target_edge
    matched_bg   = ~pred_edge & ~target_edge

    n_total = int(R.size)
    n_me = int(matched_edge.sum())
    n_ad = int(added.sum())
    n_re = int(removed.sum())
    n_mb = int(matched_bg.sum())
    union = n_me + n_ad + n_re
    wrong = n_ad + n_re
    loss = wrong / union if union > 0 else 0.0

    print(f"== histograms: {dbg_path.name}  vs  {tgt_path.name}  "
          f"({R.shape[1]}x{R.shape[0]}) ==")
    print(f"  total px:      {n_total:,}")
    print(f"  matched edge:  {n_me:,}  ({100*n_me/n_total:6.3f} %)")
    print(f"  added (FP):    {n_ad:,}  ({100*n_ad/n_total:6.3f} %)")
    print(f"  removed (FN):  {n_re:,}  ({100*n_re/n_total:6.3f} %)")
    print(f"  matched bg:    {n_mb:,}  ({100*n_mb/n_total:6.3f} %)")
    print(f"  union={union:,}  wrong={wrong:,}  loss=wrong/union={loss:.4f}")
    print()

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


# ---------------------------------------------------------------------------
# --levels (new mode)
# ---------------------------------------------------------------------------

def levels_view(dbg_path: Path) -> None:
    """Per multi-Canny G-level: number of 4-conn segments, pixel count,
    mean prob (= 1 - mean R / 255). Prob precision is 1/256 because the
    source image already rounded mean prob to u8."""
    img = cv2.imread(str(dbg_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[skip] cannot read {dbg_path.name}", file=sys.stderr)
        return
    G = img[..., 1]; R = img[..., 2]

    g_flat = G.ravel()
    r_flat = R.ravel().astype(np.float64)
    sum_R = np.bincount(g_flat, weights=r_flat, minlength=256)
    cnt   = np.bincount(g_flat, minlength=256)

    print(f"== levels: {dbg_path.name}  ({R.shape[1]}x{R.shape[0]}) ==")
    print(f"  {'level':>5}  {'segments':>9}  {'pixels':>10}  {'mean prob':>10}")
    total_segments = 0
    for v in range(255):                       # skip 255 (bg by convention)
        if cnt[v] == 0:
            continue
        mask_v = (G == v).astype(np.uint8)
        n_cc, _, _, _ = cv2.connectedComponentsWithStats(
            mask_v, connectivity=4)
        n_seg = n_cc - 1                       # subtract bg label
        mr_u8 = sum_R[v] / cnt[v]              # 0..255
        prob  = 1.0 - mr_u8 / 255.0
        total_segments += n_seg
        print(f"  {v:5d}  {n_seg:9d}  {int(cnt[v]):10,d}  {prob:10.6f}")
    print(f"  total segments (G in [0,254]): {total_segments:,}")
    print()


def levels_need_view(dbg_path: Path, tgt_path: Path,
                     edge_thr: int) -> None:
    """Per G-level: mean prob + two target-driven optima.

    opt_B (per-segment majority): for each 4-conn segment at this level,
        decide "include" if more than half its pixels are target=edge.
        Aggregate include-fraction weighted by segment size — the upper
        bound on what any per-segment commit policy can achieve here.
        In [0, 1]: 0.0 = exclude all, 1.0 = include all.

    opt_C (per-level optimal threshold): find the prob cutoff t that,
        applied to segment-mean prob (commit if prob > t), minimises
        FP + FN inside the level. Returned in prob convention (same as
        ``mced-infer --threshold``).

    Both express "what would be optimal for this level" — opt_B as a
    target inclusion fraction, opt_C as an actionable threshold.
    """
    img = cv2.imread(str(dbg_path), cv2.IMREAD_COLOR)
    tgt = cv2.imread(str(tgt_path), cv2.IMREAD_GRAYSCALE)
    if img is None or tgt is None:
        print(f"[skip] cannot read {dbg_path.name} / {tgt_path.name}",
              file=sys.stderr)
        return
    G = img[..., 1]; R = img[..., 2]
    if R.shape != tgt.shape:
        print(f"[skip] shape mismatch {dbg_path.name}: "
              f"dbgrg={R.shape} target={tgt.shape}", file=sys.stderr)
        return
    target_edge = (tgt < edge_thr)

    g_flat = G.ravel()
    r_flat = R.ravel().astype(np.float64)
    te_flat = target_edge.ravel().astype(np.int64)
    sum_R = np.bincount(g_flat, weights=r_flat, minlength=256)
    cnt   = np.bincount(g_flat, minlength=256)

    print(f"== levels-need: {dbg_path.name}  vs  {tgt_path.name}  "
          f"({R.shape[1]}x{R.shape[0]}) ==")
    print(f"  {'level':>5}  {'segs':>5}  {'pixels':>10}  "
          f"{'mean prob':>10}  {'opt_B':>7}  {'opt_C':>7}  "
          f"{'diff':>8}  {'rel':>8}")

    for v in range(255):
        if cnt[v] == 0:
            continue
        mask_v = (G == v).astype(np.uint8)
        n_cc, labels, _, _ = cv2.connectedComponentsWithStats(
            mask_v, connectivity=4)
        n_seg = n_cc - 1
        if n_seg == 0:
            continue
        total_px = int(cnt[v])

        flat_lab = labels.ravel()
        in_v = flat_lab > 0
        edges_per_seg = np.bincount(
            flat_lab[in_v], weights=te_flat[in_v], minlength=n_cc
        )[1:].astype(np.int64)
        sizes_per_seg = np.bincount(
            flat_lab[in_v], minlength=n_cc
        )[1:].astype(np.int64)
        bg_per_seg = sizes_per_seg - edges_per_seg
        sum_r_per_seg = np.bincount(
            flat_lab[in_v], weights=r_flat[in_v], minlength=n_cc
        )[1:]
        prob_per_seg = 1.0 - (sum_r_per_seg / np.maximum(sizes_per_seg, 1)) / 255.0

        # mean prob across all pixels at this level (weighted by size)
        mean_prob = 1.0 - (sum_R[v] / cnt[v]) / 255.0

        # B: per-segment majority, weighted by size
        majority_edge = edges_per_seg * 2 > sizes_per_seg
        opt_B = int(sizes_per_seg[majority_edge].sum()) / total_px

        # C: optimal threshold on segment prob
        # Sort segments by prob descending; "include first K" gives
        # wrong(K) = sum(bg of first K) + sum(edges of remaining).
        order = np.argsort(-prob_per_seg, kind="stable")
        sorted_b = bg_per_seg[order]
        sorted_e = edges_per_seg[order]
        sorted_p = prob_per_seg[order]
        cum_b = np.concatenate([[0], np.cumsum(sorted_b)])
        cum_e = np.concatenate([[0], np.cumsum(sorted_e)])
        total_e = int(sorted_e.sum())
        wrong_per_K = cum_b + (total_e - cum_e)        # length N+1
        best_K = int(np.argmin(wrong_per_K))
        if best_K == 0:
            opt_C = 1.0                                 # include none
        elif best_K == n_seg:
            opt_C = 0.0                                 # include all
        else:
            # threshold strictly between sorted_p[best_K-1] (included)
            # and sorted_p[best_K] (excluded). Use midpoint.
            opt_C = float((sorted_p[best_K - 1] + sorted_p[best_K]) / 2.0)

        diff = opt_C - mean_prob
        rel = diff / mean_prob if mean_prob > 1e-6 else float("nan")
        rel_str = f"{rel:+8.2%}" if rel == rel else "   n/a"
        print(f"  {v:5d}  {n_seg:5d}  {total_px:10,d}  "
              f"{mean_prob:10.6f}  {opt_B:7.4f}  {opt_C:7.4f}  "
              f"{diff:+8.4f}  {rel_str}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dbgrg", type=Path,
                    help=".dbgrg.png file or directory")
    ap.add_argument("target", type=Path, nargs="?", default=None,
                    help="target outline file or directory "
                         "(required only for --histograms)")
    ap.add_argument("--levels", action="store_true",
                    help="per-G-level segment count + mean prob "
                         "(default if no mode flag given)")
    ap.add_argument("--levels-need", action="store_true",
                    help="per-G-level segment count + mean prob + "
                         "per-level optimal thresholds (opt_B, opt_C); "
                         "requires target")
    ap.add_argument("--histograms", action="store_true",
                    help="legacy mode: matched_edge / added FP / removed FN "
                         "histograms by G and R (requires target)")
    ap.add_argument("--pred-thr", type=int, default=128,
                    help="(--histograms) model decision: R < pred_thr counts "
                         "as edge (default 128 → prob > 0.5)")
    ap.add_argument("--edge-thr", type=int, default=128,
                    help="(--histograms) target: u8 < edge_thr counts as edge")
    ap.add_argument("--bins", type=int, default=16,
                    help="(--histograms) histogram buckets, must divide 256")
    args = ap.parse_args()

    # default = --levels
    if not (args.levels or args.levels_need or args.histograms):
        args.levels = True

    needs_target = args.levels_need or args.histograms
    if needs_target and args.target is None:
        ap.error("--levels-need / --histograms require a target argument")
    if args.histograms and 256 % args.bins != 0:
        print(f"--bins must divide 256 (got {args.bins})", file=sys.stderr)
        return 1

    n = 0
    for dbg in _iter_files(args.dbgrg):
        if args.levels:
            levels_view(dbg)
        tgt = _find_target(dbg, args.target) if needs_target else None
        if needs_target and tgt is None:
            print(f"[skip] no target for {dbg.name}", file=sys.stderr)
            continue
        if args.levels_need:
            levels_need_view(dbg, tgt, args.edge_thr)
        if args.histograms:
            histograms_view(dbg, tgt, args.pred_thr, args.edge_thr, args.bins)
        n += 1
    if n == 0:
        print("no files analysed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
