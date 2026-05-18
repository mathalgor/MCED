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

  --levels-need Like --levels, but also adds target-filtered columns
                so you can compare what the model produces with what the
                target actually wants per level:
                  * segs_T, pixels_T = count of 4-conn segments at this
                                       level whose majority of pixels are
                                       target=edge, and their total pixel
                                       count
                  * mean prob_T      = mean prob restricted to those
                                       target-majority segments (n/a if
                                       no such segment at this level)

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
    """Yield .dbgrg.png inputs.

    Single-file argument: pass through as-is.
    Directory argument: only files whose stem ends with ``.dbgrg`` (i.e.
    ``*.dbgrg.png``). Plain outlines (``<stem>.png`` produced by
    mced-infer alongside the dbgrg) are skipped — they're not RGB
    debug images and would give garbage R/G channels. Compare those
    with tools/compare_outlines.py instead.
    """
    if dbg.is_file():
        yield dbg
        return
    if not dbg.is_dir():
        print(f"dbgrg is not a file or dir: {dbg}", file=sys.stderr)
        return
    n_total = n_kept = 0
    for f in sorted(dbg.iterdir()):
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
            continue
        n_total += 1
        if not f.stem.endswith(".dbgrg"):
            continue
        n_kept += 1
        yield f
    if n_kept == 0 and n_total > 0:
        print(f"[warn] {n_total} images in {dbg} but none match *.dbgrg.*; "
              f"use tools/compare_outlines.py for plain outline PNGs",
              file=sys.stderr)


def _find_sibling_outline(dbg_path: Path) -> Path | None:
    """For ``<stem>.dbgrg.png`` look for ``<stem>.png`` (or another image
    ext) in the same directory — that's the model's binary outline."""
    if not dbg_path.stem.endswith(".dbgrg"):
        return None
    base = dbg_path.stem[: -len(".dbgrg")]
    for ext in IMAGE_EXTS:
        cand = dbg_path.parent / f"{base}{ext}"
        if cand.exists() and cand != dbg_path:
            return cand
    return None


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


_LN_COLS = 7  # tuple width per level: (n_seg, total_px, sum_R,
              #                       segs_T, pixels_T, sum_R_T, pixels_O)


def _print_levels_need_table(per_level: dict[int, tuple], header: str) -> None:
    print(header)
    print(f"  {'level':>5}  {'segs':>5}  {'pixels':>10}  {'mean prob':>10}  "
          f"|  {'segs_T':>6}  {'%segs':>6}  {'pixels_T':>10}  {'%pixels':>7}  "
          f"{'mean prob_T':>12}  "
          f"|  {'pixels_O':>10}  {'%pixels_O':>9}  {'T/O':>7}")
    for v in sorted(per_level):
        (n_seg, total_px, sum_R,
         segs_T, pixels_T, sum_R_T, pixels_O) = per_level[v]
        if total_px == 0 or n_seg == 0:
            continue
        mean_prob = 1.0 - (sum_R / total_px) / 255.0
        if pixels_T > 0:
            mean_prob_T = 1.0 - (sum_R_T / pixels_T) / 255.0
            mean_prob_T_str = f"{mean_prob_T:12.6f}"
        else:
            mean_prob_T_str = f"{'n/a':>12}"
        pct_segs = 100.0 * segs_T / n_seg
        pct_px = 100.0 * pixels_T / total_px
        pct_O = 100.0 * pixels_O / total_px
        if pct_O > 0:
            ratio_str = f"{pct_px / pct_O:7.3f}"
        elif pct_px == 0:
            ratio_str = f"{'—':>7}"           # both zero → undefined, blank-ish
        else:
            ratio_str = f"{'inf':>7}"         # target wants pixels, model committed 0
        print(f"  {v:5d}  {n_seg:5d}  {int(total_px):10,d}  {mean_prob:10.6f}  "
              f"|  {segs_T:6d}  {pct_segs:5.1f}%  "
              f"{int(pixels_T):10,d}  {pct_px:6.2f}%  {mean_prob_T_str}  "
              f"|  {int(pixels_O):10,d}  {pct_O:8.2f}%  {ratio_str}")
    print()


def levels_need_compute(dbg_path: Path, tgt_path: Path,
                        edge_thr: int) -> dict[int, tuple] | None:
    """Per-level tuple
    ``(n_seg, total_px, sum_R, segs_T, pixels_T, sum_R_T, pixels_O)``
    or None on read/shape error.

    pixels_O = pixels at this level that are also "edge" in the
    sibling outline ``<stem>.png`` next to the .dbgrg.png (i.e. the
    model's binary commit decision). Missing sibling → pixels_O = 0
    in the row but a warning is printed once per file.
    """
    img = cv2.imread(str(dbg_path), cv2.IMREAD_COLOR)
    tgt = cv2.imread(str(tgt_path), cv2.IMREAD_GRAYSCALE)
    if img is None or tgt is None:
        print(f"[skip] cannot read {dbg_path.name} / {tgt_path.name}",
              file=sys.stderr)
        return None
    G = img[..., 1]; R = img[..., 2]
    if R.shape != tgt.shape:
        print(f"[skip] shape mismatch {dbg_path.name}: "
              f"dbgrg={R.shape} target={tgt.shape}", file=sys.stderr)
        return None
    target_edge = (tgt < edge_thr)

    # Sibling outline (.png) for the pixels_O column. Optional.
    out_path = _find_sibling_outline(dbg_path)
    outline_edge = None
    if out_path is not None:
        outline = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
        if outline is not None and outline.shape == R.shape:
            outline_edge = (outline < edge_thr)
        else:
            print(f"[warn] sibling outline {out_path.name} unreadable / "
                  f"shape mismatch — pixels_O = 0", file=sys.stderr)
    else:
        print(f"[warn] no sibling outline next to {dbg_path.name} — "
              f"pixels_O = 0", file=sys.stderr)

    g_flat = G.ravel()
    r_flat = R.ravel().astype(np.float64)
    te_flat = target_edge.ravel().astype(np.int64)
    sum_R_per_v = np.bincount(g_flat, weights=r_flat, minlength=256)
    cnt_per_v = np.bincount(g_flat, minlength=256)
    if outline_edge is not None:
        oe_flat = outline_edge.ravel().astype(np.int64)
        cnt_O_per_v = np.bincount(g_flat, weights=oe_flat, minlength=256)
    else:
        cnt_O_per_v = np.zeros(256, dtype=np.float64)

    out: dict[int, tuple] = {}
    for v in range(255):
        if cnt_per_v[v] == 0:
            continue
        mask_v = (G == v).astype(np.uint8)
        n_cc, labels, _, _ = cv2.connectedComponentsWithStats(
            mask_v, connectivity=4)
        n_seg = n_cc - 1
        if n_seg == 0:
            continue
        flat_lab = labels.ravel()
        in_v = flat_lab > 0
        edges_per_seg = np.bincount(
            flat_lab[in_v], weights=te_flat[in_v], minlength=n_cc
        )[1:].astype(np.int64)
        sizes_per_seg = np.bincount(
            flat_lab[in_v], minlength=n_cc
        )[1:].astype(np.int64)
        sum_r_per_seg = np.bincount(
            flat_lab[in_v], weights=r_flat[in_v], minlength=n_cc
        )[1:]
        majority_edge = edges_per_seg * 2 > sizes_per_seg
        segs_T = int(majority_edge.sum())
        pixels_T = int(sizes_per_seg[majority_edge].sum())
        sum_R_T = float(sum_r_per_seg[majority_edge].sum()) if pixels_T else 0.0
        pixels_O = int(cnt_O_per_v[v])
        out[v] = (n_seg, int(cnt_per_v[v]), float(sum_R_per_v[v]),
                  segs_T, pixels_T, sum_R_T, pixels_O)
    return out


def _accumulate(acc: dict[int, tuple], pl: dict[int, tuple]) -> None:
    for v, t in pl.items():
        if v in acc:
            acc[v] = tuple(a + b for a, b in zip(acc[v], t))
        else:
            acc[v] = t


def levels_need_view(dbg_path: Path, tgt_path: Path,
                     edge_thr: int) -> dict[int, tuple] | None:
    """Print the per-file table and return the per-level accumulator
    dict (for cross-file summary). See ``levels_need_compute`` for the
    tuple shape and the table layout for the reading guide."""
    pl = levels_need_compute(dbg_path, tgt_path, edge_thr)
    if pl is None:
        return None
    img_shape_hint = ""                                    # purely cosmetic
    _print_levels_need_table(
        pl,
        header=(f"== levels-need: {dbg_path.name}  vs  "
                f"{tgt_path.name} ==")
    )
    return pl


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
    levels_need_acc: dict[int, tuple] = {}
    n_levels_need = 0
    for dbg in _iter_files(args.dbgrg):
        if args.levels:
            levels_view(dbg)
        tgt = _find_target(dbg, args.target) if needs_target else None
        if needs_target and tgt is None:
            print(f"[skip] no target for {dbg.name}", file=sys.stderr)
            continue
        if args.levels_need:
            pl = levels_need_view(dbg, tgt, args.edge_thr)
            if pl is not None:
                _accumulate(levels_need_acc, pl)
                n_levels_need += 1
        if args.histograms:
            histograms_view(dbg, tgt, args.pred_thr, args.edge_thr, args.bins)
        n += 1

    if args.levels_need and n_levels_need > 1:
        _print_levels_need_table(
            levels_need_acc,
            header=f"== levels-need: SUMMARY across {n_levels_need} files =="
        )

    if n == 0:
        print("no files analysed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
