"""Pixel-level loss for MCED.

Weighted Jaccard-style loss:

    overshoot  = false positives  (pred=edge, target=bg)
    undershoot = false negatives  (pred=bg,   target=edge)
    union      = |{ p : pred(p)=edge OR target(p)=edge }|
    loss       = (FP_WEIGHT · overshoot + undershoot) / union

With ``FP_WEIGHT = 2.0`` adding a wrong pixel is penalised twice as much
as missing one — biases the model toward sparser, cleaner outlines.

Differentiable relaxation: with s = sigmoid(pred_logits) and binary
target t ∈ {0, 1},

    overshoot_soft  = Σ s · (1 − t)
    undershoot_soft = Σ (1 − s) · t
    union_soft      = Σ (s + t − s · t)
    loss            = (2·overshoot_soft + undershoot_soft) / max(union_soft, 1)
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def mse_loss(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mean squared error between sigmoid(logits) and binary target.

        L = mean( (sigmoid(logits) − target)² )

    With binary target t ∈ {0, 1} this is L2 distance per pixel — every
    pixel contributes equally, regardless of how many edges there are
    in the image. Simpler than Jaccard, no 1/union scaling; gives a
    stronger early-training gradient on confident-bg pixels (where
    Jaccard gradient is weak)."""
    if pred_logits.shape != target.shape:
        raise ValueError(
            f"shape mismatch: pred={tuple(pred_logits.shape)} "
            f"target={tuple(target.shape)}")
    s = torch.sigmoid(pred_logits)
    diff = s - target
    loss = (diff * diff).mean()
    return loss, {"mse": loss}


def pixel_loss(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weighted Jaccard loss: (FP_WEIGHT·overshoot + undershoot) / union."""
    if pred_logits.shape != target.shape:
        raise ValueError(
            f"shape mismatch: pred={tuple(pred_logits.shape)} "
            f"target={tuple(target.shape)}")
    s = torch.sigmoid(pred_logits)
    overshoot  = (s * (1.0 - target)).sum()
    undershoot = ((1.0 - s) * target).sum()
    union      = (s + target - s * target).sum()
    wrong = overshoot + undershoot
    loss  = wrong / union.clamp_min(1.0)
    return loss, {
        "overshoot": overshoot,
        "undershoot": undershoot,
        "wrong": wrong,
        "union": union,
    }


@torch.no_grad()
def hard_pixel_counts(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    target_thr: float = 0.5,
) -> dict[str, float]:
    """Non-differentiable wrong/union counts (for logging)."""
    pred_b = pred_logits > 0
    target_b = target > target_thr
    wrong = int((pred_b ^ target_b).sum().item())
    union = int((pred_b | target_b).sum().item())
    return {
        "wrong_px": wrong,
        "union_px": union,
        "total_px": int(target.numel()),
        "loss": (wrong / union) if union > 0 else 0.0,
    }


# ============================================================================
# 4-connected segments of the multi-Canny gray map.
# Kept here (and only here) because mced-infer / mced-edge-ratio /
# mced-precompute-segments still consume it.
# ============================================================================


def compute_segments(
    gray: torch.Tensor,
    bg_thr: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """4-connected flood-fill on a single-channel gray tensor.

    Args:
        gray: ``(H, W)`` or ``(1, H, W)`` or ``(1, 1, H, W)`` float tensor
            with values in ``[0, 1]`` (edge=1 convention from MCEDDataset).
        bg_thr: pixels with ``gray <= bg_thr`` are treated as background.

    Returns:
        - ``segments``: ``(H, W)`` int64 tensor, 0 = background, 1..N =
          segment IDs.
        - ``sizes``: ``(N,)`` int64 tensor, pixel count per segment.
        - ``extents``: ``(N,)`` int64 tensor, bbox area per segment.
    """
    g = gray.detach().cpu().numpy()
    while g.ndim > 2:
        g = g[0]
    g_u8 = np.round(np.clip(g, 0.0, 1.0) * 255.0).astype(np.uint8)
    bg_cutoff = int(round(bg_thr * 255.0))

    labels = np.zeros(g_u8.shape, dtype=np.int32)
    sizes_arrs: list[np.ndarray] = []
    extents_arrs: list[np.ndarray] = []
    next_id = 1
    for v in np.unique(g_u8):
        if int(v) <= bg_cutoff:
            continue
        mask_v = (g_u8 == v).astype(np.uint8)
        n_cc, ll, stats, _ = cv2.connectedComponentsWithStats(
            mask_v, connectivity=4)
        if n_cc <= 1:
            continue
        nz = ll > 0
        labels[nz] = ll[nz] + (next_id - 1)
        sizes_arrs.append(stats[1:n_cc, cv2.CC_STAT_AREA])
        extents_arrs.append(stats[1:n_cc, cv2.CC_STAT_WIDTH] *
                            stats[1:n_cc, cv2.CC_STAT_HEIGHT])
        next_id += n_cc - 1

    if sizes_arrs:
        sizes = np.concatenate(sizes_arrs).astype(np.int64)
        extents = np.concatenate(extents_arrs).astype(np.int64)
    else:
        sizes = np.empty(0, dtype=np.int64)
        extents = np.empty(0, dtype=np.int64)

    return (
        torch.from_numpy(labels.astype(np.int64)),
        torch.from_numpy(sizes),
        torch.from_numpy(extents),
    )
