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
from mced.model import TEED

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 7]


def _load_model(ckpt_path: Path, device: str) -> TEED:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TEED().to(device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def _to_outline_png(prob: np.ndarray, threshold: float) -> np.ndarray:
    """prob in [0,1], edge=high. Returns uint8 dark-on-white outline."""
    edge = prob > threshold
    out = np.full(prob.shape, 255, dtype=np.uint8)
    out[edge] = 0
    return out


def _segment_postproc(
    prob: np.ndarray,
    gray_tensor_01: torch.Tensor,
    threshold: float,
) -> np.ndarray:
    """For each segment of gray, commit if mean(prob_in_seg) > threshold.
    Returns a binary edge map (bool)."""
    segments, _, _ = compute_segments(gray_tensor_01)
    seg = segments.cpu().numpy()
    edge = np.zeros_like(prob, dtype=bool)
    n = int(seg.max())
    if n == 0:
        return edge
    # vectorised mean per segment via bincount
    flat_seg = seg.ravel()
    flat_prob = prob.ravel().astype(np.float64)
    in_seg = flat_seg > 0
    sums = np.bincount(flat_seg[in_seg], weights=flat_prob[in_seg], minlength=n + 1)
    counts = np.bincount(flat_seg[in_seg], minlength=n + 1)
    means = np.zeros(n + 1)
    means[1:] = sums[1:] / np.maximum(counts[1:], 1)
    commit = means > threshold
    commit[0] = False
    edge = commit[seg]
    return edge


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", type=Path, help="checkpoint .pt produced by mced-train")
    ap.add_argument("in_dir", type=Path, help="folder of RGB images")
    ap.add_argument("out_dir", type=Path, help="where to write predicted outlines")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--segment-postproc", action="store_true",
                    help="commit whole 4-conn segments of the gray map "
                         "based on mean predicted probability")
    ap.add_argument("--save-prob", action="store_true",
                    help="also write a 0..255 probability map (suffix .prob.png)")
    ap.add_argument("--save-gray", action="store_true",
                    help="also write the multi-Canny gray map (suffix .gray.png)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if not args.in_dir.is_dir():
        print(f"in_dir is not a directory: {args.in_dir}", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = _load_model(args.ckpt, args.device)
    print(f"loaded: {args.ckpt}  device={args.device}  "
          f"threshold={args.threshold}  segment_postproc={args.segment_postproc}")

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

        if args.segment_postproc:
            edge = _segment_postproc(prob, torch.from_numpy(gray01),
                                     args.threshold)
            outline = np.full(prob.shape, 255, dtype=np.uint8)
            outline[edge] = 0
        else:
            outline = _to_outline_png(prob, args.threshold)

        dt = (time.perf_counter() - t_one) * 1000
        stem = src.stem
        cv2.imwrite(str(args.out_dir / f"{stem}.png"), outline, PNG_PARAMS)
        if args.save_prob:
            prob_u8 = np.round(np.clip(prob, 0, 1) * 255).astype(np.uint8)
            cv2.imwrite(str(args.out_dir / f"{stem}.prob.png"), prob_u8, PNG_PARAMS)
        if args.save_gray:
            cv2.imwrite(str(args.out_dir / f"{stem}.gray.png"), gray_u8, PNG_PARAMS)

        edge_px = int(np.count_nonzero(outline == 0))
        print(f"{src.name} -> {stem}.png  [{dt:.0f} ms  edges={edge_px} px]")
        ok += 1

    total = time.perf_counter() - t0
    print(f"Done. OK: {ok}, errors: {fail}  total={total:.2f} s")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
