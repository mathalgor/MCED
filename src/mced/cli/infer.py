#!/usr/bin/env python3
"""Run a trained MCED model on a folder of RGB images.

For each input image we:
  1. compute the multi-Canny gray map (same as `mced-gen-gray`),
  2. feed it to the model and take the final fused output,
  3. (optionally) post-process with segment-coherent decisions
     (`--segment-postproc`): for each 4-connected segment of the gray
     map, commit the whole segment to the outline iff the mean predicted
     probability inside the segment crosses ``--threshold``,
  4. write the result as a dark-on-white PNG.

Usage:

    mced-infer <ckpt> <in_dir> <out_dir>
        [--threshold 0.5]
        [--segment-postproc]
        [--save-prob]      # also write a 0..255 probability map alongside
        [--save-gray]      # also write the multi-Canny gray map
        [--device cuda|cpu]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import mced
from mced.loss import compute_segments
from mced.model import MODELS, TEED

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 7]


def _load_model(ckpt_path: Path, device: str,
                model_override: str | None = None):
    """Load a checkpoint, auto-picking the model class from ckpt['args']
    ['model'] when present. ``model_override`` forces a specific class."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    name = model_override
    if name is None and isinstance(ckpt, dict):
        name = (ckpt.get("args") or {}).get("model")
    if name is None:
        name = "teed"                                   # back-compat default
    if name not in MODELS:
        raise SystemExit(f"unknown model in checkpoint: {name!r}; "
                         f"override with --model {list(MODELS)}")
    model = MODELS[name]().to(device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    print(f"loaded model: {name}  ({sum(p.numel() for p in model.parameters()):,} params)")
    return model


def _to_outline_png(prob: np.ndarray, threshold: float,
                    gray_u8: np.ndarray | None = None) -> np.ndarray:
    """prob in [0,1], edge=high. Returns uint8 dark-on-white outline.

    If ``gray_u8`` is given, pixels with ``gray_u8 == 255`` (no edge
    candidate in multi-Canny) are forced to background regardless of
    prob. Free gating: no segment computation, just a boolean AND."""
    edge = prob > threshold
    if gray_u8 is not None:
        edge &= (gray_u8 < 255)
    out = np.full(prob.shape, 255, dtype=np.uint8)
    out[edge] = 0
    return out


def _segment_postproc(
    prob: np.ndarray,
    gray_tensor_01: torch.Tensor,
    threshold: float,
    strength_ratio: float = 1.0,
    seg: np.ndarray | None = None,
) -> np.ndarray:
    """For each segment of gray, commit if mean(prob_in_seg) * strength > threshold.

    ``strength_ratio`` (R) shapes the per-segment strength weight along
    the multi-Canny level (0=strongest edge, 254=weakest):

        strength(level) = R ** (level / 254)

      * R = 1.0 (default) — strength is uniformly 1; no rescaling, plain
        ``mean(prob) > threshold`` test.
      * R < 1 — strong segments (level≈0) keep strength≈1, weak
        segments (level≈254) get strength≈R. Effective ratio between
        strongest and weakest segments is ``1 / R``. E.g. R=0.05 means
        a level-0 segment is 20× easier to commit than level-254.

    Returns a binary edge map (bool).
    """
    if seg is None:
        segments, _, _ = compute_segments(gray_tensor_01)
        seg = segments.cpu().numpy()
    edge = np.zeros_like(prob, dtype=bool)
    n = int(seg.max())
    if n == 0:
        return edge
    # vectorised mean(prob) per segment via bincount
    flat_seg = seg.ravel()
    flat_prob = prob.ravel().astype(np.float64)
    in_seg = flat_seg > 0
    sums = np.bincount(flat_seg[in_seg], weights=flat_prob[in_seg],
                       minlength=n + 1)
    counts = np.bincount(flat_seg[in_seg], minlength=n + 1)
    means = np.zeros(n + 1)
    means[1:] = sums[1:] / np.maximum(counts[1:], 1)

    if strength_ratio < 1.0:
        # All pixels in a segment share the same gray value, so any pixel
        # gives the segment's level. Use the per-segment mean of gray_01
        # to recover it numerically (avoids picking a random pixel per id).
        gray01 = gray_tensor_01.detach().cpu().numpy()
        while gray01.ndim > 2:
            gray01 = gray01[0]
        flat_g = gray01.ravel().astype(np.float64)
        g_sums = np.bincount(flat_seg[in_seg], weights=flat_g[in_seg],
                             minlength=n + 1)
        g_means = np.zeros(n + 1)
        g_means[1:] = g_sums[1:] / np.maximum(counts[1:], 1)
        # gray01 ∈ [0, 1] (edge=1 convention) → stored u8 level
        levels = np.round((1.0 - g_means) * 255.0)         # 0=strongest, 255=bg
        strength = np.power(strength_ratio, levels / 254.0)
        scored = means * strength
    else:
        scored = means

    commit = scored > threshold
    commit[0] = False
    return commit[seg]


def _prob_to_dark_u8(prob: np.ndarray) -> np.ndarray:
    """prob ∈ [0,1] → u8 with edge=dark convention:
    prob=1.0 (edge) → 0 (dark), prob=0.0 (bg) → 255 (white)."""
    return np.round(np.clip(1.0 - prob, 0.0, 1.0) * 255.0).astype(np.uint8)


def _segment_mean_prob(
    prob: np.ndarray,
    gray_tensor_01: torch.Tensor,
    seg: np.ndarray | None = None,
) -> np.ndarray:
    """For each pixel, return the mean probability over its 4-conn gray
    segment. Pixels outside any segment get 0 (= bg in edge=1)."""
    if seg is None:
        segments, _, _ = compute_segments(gray_tensor_01)
        seg = segments.cpu().numpy()
    n = int(seg.max())
    out = np.zeros_like(prob, dtype=np.float64)
    if n == 0:
        return out
    flat_seg = seg.ravel()
    flat_prob = prob.ravel().astype(np.float64)
    in_seg = flat_seg > 0
    sums = np.bincount(flat_seg[in_seg], weights=flat_prob[in_seg],
                       minlength=n + 1)
    counts = np.bincount(flat_seg[in_seg], minlength=n + 1)
    means = np.zeros(n + 1)
    means[1:] = sums[1:] / np.maximum(counts[1:], 1)
    out = means[seg]                   # broadcast back to image
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", type=Path, help="checkpoint .pt produced by mced-train")
    ap.add_argument("in_dir", type=Path, help="folder of RGB images")
    ap.add_argument("out_dir", type=Path, help="where to write predicted outlines")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--segment-postproc", action="store_true",
                    help="commit whole 4-conn segments of the gray map "
                         "based on mean predicted probability")
    ap.add_argument("--strength-ratio", type=float, default=1.0,
                    help="(segment-postproc only) weight per-segment "
                         "prob by strength = R^(level/254). R=1 (default) "
                         "disables weighting; R<1 makes weak segments "
                         "harder to commit, e.g. R=0.05 → level-0 segments "
                         "are 20× easier to commit than level-254")
    ap.add_argument("--save-prob", action="store_true",
                    help="also write a 0..255 probability map (suffix .prob.png)")
    ap.add_argument("--save-gray", action="store_true",
                    help="also write the multi-Canny gray map (suffix .gray.png)")
    ap.add_argument("--debug-pixel", action="store_true",
                    help="debug mode: write a per-pixel dark-on-white "
                         "map of (1 - prob)*255 (suffix .dbgpx.png). "
                         "No threshold — prob=1 → 0 (dark), prob=0 → 255 "
                         "(white). Lets you see the raw confidence map "
                         "in outline convention")
    ap.add_argument("--debug-segment", action="store_true",
                    help="debug mode: per-pixel value is the mean(prob) of "
                         "its 4-conn gray segment, then mapped dark-on-white "
                         "(suffix .dbgseg.png). Pixels outside any segment "
                         "stay 255 (white)")
    ap.add_argument("--debug-rg", action="store_true",
                    help="debug mode: RGB image (suffix .dbgrg.png) where "
                         "R = .dbgseg value (segment-mean prob, dark=edge) "
                         "and G = gray_u8. Colors: "
                         "BLACK = both agree edge; WHITE (255,255,255) = "
                         "both agree bg (special case: R=255 AND original "
                         "gray=255 forces all three channels to 255); "
                         "GREEN-ish (R=0,G≈127) = model edge but gray bg "
                         "(hallucination); RED-ish (R=255,G≈0) = model bg "
                         "but gray edge (miss). B channel is 0 except in "
                         "the WHITE bg case")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model", choices=list(MODELS), default=None,
                    help="override model class (default: read from "
                         "ckpt['args']['model'], or 'teed' for old checkpoints)")
    args = ap.parse_args()

    if not args.in_dir.is_dir():
        print(f"in_dir is not a directory: {args.in_dir}", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = _load_model(args.ckpt, args.device, model_override=args.model)
    print(f"loaded: {args.ckpt}  device={args.device}  "
          f"threshold={args.threshold}  segment_postproc={args.segment_postproc}"
          f"{f' strength_ratio={args.strength_ratio}' if args.segment_postproc else ''}")

    ok = fail = 0
    t0 = time.perf_counter()
    for src in sorted(args.in_dir.iterdir()):
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
            continue
        rgb = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if rgb is None:
            print(f"[skip] {src.name}: cannot read", file=sys.stderr)
            fail += 1
            continue

        t_one = time.perf_counter()
        gray_u8 = np.asarray(mced.multi_canny(rgb))           # dark-on-white
        gray01 = (255.0 - gray_u8.astype(np.float32)) / 255.0  # edge=1
        x = torch.from_numpy(gray01).unsqueeze(0).unsqueeze(0).to(args.device)

        with torch.no_grad():
            outs = model(x)
            prob = torch.sigmoid(outs[-1])[0, 0].cpu().numpy()

        # Compute 4-conn segments once if any consumer needs them
        # (segment-postproc + debug-segment + debug-rg all share the same
        # flood-fill — used to run it twice on the heavy combo).
        seg_arr = None
        if args.segment_postproc or args.debug_segment or args.debug_rg:
            segments_t, _, _ = compute_segments(torch.from_numpy(gray01))
            seg_arr = segments_t.cpu().numpy()

        if args.segment_postproc:
            edge = _segment_postproc(prob, torch.from_numpy(gray01),
                                     args.threshold,
                                     strength_ratio=args.strength_ratio,
                                     seg=seg_arr)
            outline = np.full(prob.shape, 255, dtype=np.uint8)
            outline[edge] = 0
        else:
            outline = _to_outline_png(prob, args.threshold, gray_u8=gray_u8)

        dt = (time.perf_counter() - t_one) * 1000
        stem = src.stem
        cv2.imwrite(str(args.out_dir / f"{stem}.png"), outline, PNG_PARAMS)
        if args.save_prob:
            prob_u8 = np.round(np.clip(prob, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(str(args.out_dir / f"{stem}.prob.png"), prob_u8, PNG_PARAMS)
        if args.save_gray:
            cv2.imwrite(str(args.out_dir / f"{stem}.gray.png"), gray_u8, PNG_PARAMS)
        if args.debug_pixel:
            dbg_px = _prob_to_dark_u8(prob)
            cv2.imwrite(str(args.out_dir / f"{stem}.dbgpx.png"), dbg_px, PNG_PARAMS)
        if args.debug_segment or args.debug_rg:
            seg_mean = _segment_mean_prob(prob, torch.from_numpy(gray01),
                                          seg=seg_arr)
            dbg_seg = _prob_to_dark_u8(seg_mean)
            if args.debug_segment:
                cv2.imwrite(str(args.out_dir / f"{stem}.dbgseg.png"),
                            dbg_seg, PNG_PARAMS)
        if args.debug_rg:
            # OpenCV wants BGR. R = dbg_seg, G = gray_u8, B = 0 by default. The
            # "both agree bg" case (R=255 AND original gray=255) is
            # forced to pure WHITE (255,255,255).
            R = dbg_seg
            both_bg = (R == 255) & (gray_u8 == 255)
            G = np.where(both_bg, 255, gray_u8).astype(np.uint8)
            B = np.where(both_bg, 255, 0).astype(np.uint8)
            rgb_dbg = np.stack([B, G, R], axis=-1)
            cv2.imwrite(str(args.out_dir / f"{stem}.dbgrg.png"),
                        rgb_dbg, PNG_PARAMS)

        edge_px = int(np.count_nonzero(outline == 0))
        print(f"{src.name} -> {stem}.png  [{dt:.0f} ms  edges={edge_px} px]")
        ok += 1

    total = time.perf_counter() - t0
    print(f"Done. OK: {ok}, errors: {fail}  total={total:.2f} s")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
