"""Pixel-level loss for MCED.

Specification (README §4):

    L = |{ p : pred(p)=edge ∧ target(p)=bg }|        # overshoot
      + |{ p : pred(p)=bg   ∧ target(p)=edge }|      # undershoot

Hard pixel counts are not differentiable, so for training we use the
expected-value relaxation: with `s = sigmoid(pred_logits)` and binary
target `t ∈ {0,1}`,

    overshoot_soft  = s · (1 - t)     # probability of "predict edge | bg"
    undershoot_soft = (1 - s) · t     # probability of "predict bg | edge"
    L = overshoot_soft + undershoot_soft

For a binary target this is exactly |s - t| (i.e. L1 on the sigmoid),
which collapses to the hard count when s ∈ {0,1}. We report both the
soft loss (used for backprop) and the hard pixel counts (used for
logging / monitoring).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def pixel_loss(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    balanced: bool = False,
    mask: torch.Tensor | None = None,
    edge_weight: float = 1.0,
    edge_pct_norm: bool = False,
    gray_strength: torch.Tensor | None = None,
    strength_shape: str = "linear",
    strength_power: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable overshoot+undershoot loss.

    Args:
        pred_logits: raw network output, any shape.
        target: same shape as `pred_logits`, values in [0, 1] (binary edge
            masks are the typical use; soft targets work but the
            decomposition is only L1-equivalent when target ∈ {0, 1}).
        reduction: ``"mean"`` (default), ``"sum"`` or ``"none"``. Ignored
            when ``balanced=True`` (always reduced to per-class means).
        balanced: if True, normalise overshoot by the number of background
            pixels and undershoot by the number of edge pixels. This makes
            the two terms class-balanced and removes the bias that makes
            the model collapse to "predict background everywhere" on
            edge-sparse images (typical: edges are 1–5% of pixels).
            Standard in HED / RCF / BDCN / TEED.
        mask: optional same-shape float tensor with non-zero values for
            pixels to keep and zero for pixels to ignore. Used by
            ``--gate-by-gray`` in training so the loss is only computed
            inside multi-Canny segments — matches what
            ``mced-infer --segment-postproc`` does at inference.
        gray_strength: optional same-shape tensor in [0, 1] with the
            multi-Canny edge strength of each pixel (= dataset gray
            tensor). If provided, per-pixel weights are applied:
            ``undershoot *= gray`` and ``overshoot *= (1 - gray)``. This
            penalises missing strong edges and adding weak / out-of-gray
            edges proportionally — model is allowed to be tentative on
            strong edges (cheap to over-commit) and is hammered for
            spamming the much-more-numerous weak segments.
        edge_pct_norm: if True, BOTH overshoot and undershoot are
            normalised by the edge-pixel count (N_edge), giving a loss
            in units of "% of target edge size". Naturally penalises
            overshoot much more than undershoot (overshoot can exceed
            N_edge by N_bg/N_edge times) — useful when the model keeps
            adding noisy edges on top of the real outline. Mutually
            exclusive with ``balanced``.

    Returns:
        ``(loss, parts)`` where ``parts`` is ``{'overshoot': ..., 'undershoot': ...}``
        reduced the same way as ``loss``.
    """
    if pred_logits.shape != target.shape:
        raise ValueError(
            f"shape mismatch: pred={tuple(pred_logits.shape)} "
            f"target={tuple(target.shape)}")

    s = torch.sigmoid(pred_logits)
    overshoot = s * (1.0 - target)
    undershoot = (1.0 - s) * target
    if mask is not None:
        if mask.shape != pred_logits.shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} != "
                f"pred shape {tuple(pred_logits.shape)}")
        m = (mask > 0).to(pred_logits.dtype)
        overshoot = overshoot * m
        undershoot = undershoot * m
    else:
        m = None

    # Strength weighting: rescale per-pixel error by edge strength so
    # weak/out-of-gray overshoot is much worse than strong-edge overshoot,
    # and missing a strong edge is much worse than missing a weak one.
    over_pw = None  # per-pixel overshoot weight; None means uniform 1
    under_pw = None
    if gray_strength is not None:
        if gray_strength.shape != pred_logits.shape:
            raise ValueError(
                f"gray_strength shape {tuple(gray_strength.shape)} != "
                f"pred shape {tuple(pred_logits.shape)}")
        g = gray_strength.clamp(0.0, 1.0)
        if strength_shape == "linear":
            over_pw = (1.0 - g)
            under_pw = g
        elif strength_shape == "inverse":
            # Hyperbolic: differentiates strongly at low g for overshoot
            # and at high g for undershoot. Floor caps the weight at
            # 1/eps so bg (g=0) and the strongest possible edge (g=1)
            # don't blow up — eps=0.05 gives a max weight of 20.
            eps = 0.05
            over_pw = 1.0 / (g + eps)
            under_pw = 1.0 / (1.0 - g + eps)
        else:
            raise ValueError(f"unknown strength_shape: {strength_shape!r}")
        if strength_power != 1.0:
            # Inverse with K=2 gives max weight 400 (instead of 20) — model
            # is much more strongly steered toward "do not commit weak /
            # bg pixels". K<1 softens the curve.
            over_pw = over_pw.pow(strength_power)
            under_pw = under_pw.pow(strength_power)
        overshoot = overshoot * over_pw
        undershoot = undershoot * under_pw

    keep = 1.0 if m is None else m
    # Weighted "edge-mass" and "bg-mass" — collapse to plain counts when
    # no strength weighting is in play, so existing behaviour is preserved.
    if over_pw is None:
        bg_mass = ((1.0 - target) * keep).sum().clamp_min(1.0) \
            if m is not None else (1.0 - target).sum().clamp_min(1.0)
    else:
        bg_mass = ((1.0 - target) * over_pw * keep).sum().clamp_min(1.0) \
            if m is not None else ((1.0 - target) * over_pw).sum().clamp_min(1.0)
    if under_pw is None:
        edge_mass = (target * keep).sum().clamp_min(1.0) \
            if m is not None else target.sum().clamp_min(1.0)
    else:
        edge_mass = (target * under_pw * keep).sum().clamp_min(1.0) \
            if m is not None else (target * under_pw).sum().clamp_min(1.0)

    if edge_pct_norm:
        # Both terms normalised by the edge-mass. Symmetric in "% of
        # target": 1.0 of overshoot = exceeding target by 100%.
        over_v = overshoot.sum() / edge_mass
        under_v = undershoot.sum() / edge_mass
        return over_v + edge_weight * under_v, {
            "overshoot": over_v, "undershoot": under_v}

    if balanced:
        over_v = overshoot.sum() / bg_mass
        under_v = undershoot.sum() / edge_mass
        return over_v + edge_weight * under_v, {
            "overshoot": over_v, "undershoot": under_v}

    total = overshoot + undershoot
    if reduction == "mean":
        if m is not None:
            denom = m.sum().clamp_min(1.0)
            return total.sum() / denom, {
                "overshoot": overshoot.sum() / denom,
                "undershoot": undershoot.sum() / denom,
            }
        return total.mean(), {
            "overshoot": overshoot.mean(),
            "undershoot": undershoot.mean(),
        }
    if reduction == "sum":
        return total.sum(), {
            "overshoot": overshoot.sum(),
            "undershoot": undershoot.sum(),
        }
    if reduction == "none":
        return total, {"overshoot": overshoot, "undershoot": undershoot}
    raise ValueError(f"unknown reduction: {reduction!r}")


# ============================================================================
# Segment-aware loss (README §4.1)
# ----------------------------------------------------------------------------
# A "segment" is a 4-connected maximal component of pixels sharing the same
# multi-Canny gray value. Background pixels (gray == 0 in the edge=1
# convention, i.e. they were never written by the Canny sweep) are NOT
# segments — they are excluded from the loss.
#
# For each segment we compute |mean(sigmoid(pred)) - mean(target)| and weight
# either by pixel count (= average per-segment error) or by bbox extent
# (= weight large/elongated segments more, regardless of their pixel mass).
# The motivation for the extent variant: missing or hallucinating a long thin
# line matters as much as missing a chunky one, even though it has fewer
# pixels.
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
    # Quantize back to uint8 so equal-value test is exact.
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
        # Vectorised: shift all CC labels (1..n_cc-1) by (next_id - 1) and
        # paste in one masked assignment. The inner per-CC Python loop was
        # O(unique_values * num_cc * H * W) and dominated runtime on large
        # multi-Canny maps; this is O(H * W) per value instead.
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


def _balance_by_class(
    err: torch.Tensor, w: torch.Tensor, target_means: torch.Tensor,
    edge_thr: float = 0.5,
    edge_weight: float = 1.0,
) -> torch.Tensor:
    """Class-balanced weighted mean: split segments into edge / bg by
    ``target_mean > edge_thr``, compute one weighted mean per class so
    each class contributes the same regardless of how many segments fall
    in it, and sum the two terms (with ``edge_weight`` scaling the edge
    term — 1.0 = fully balanced, <1.0 less aggressive on edges, >1.0
    more). Mirrors the pixel-loss balanced decomposition at the segment
    level."""
    if err.numel() == 0:
        return err.sum()
    is_edge = target_means > edge_thr
    is_bg = ~is_edge
    edge_w_sum = (w * is_edge).sum().clamp_min(1.0)
    bg_w_sum = (w * is_bg).sum().clamp_min(1.0)
    edge_term = (err * w * is_edge).sum() / edge_w_sum
    bg_term = (err * w * is_bg).sum() / bg_w_sum
    return bg_term + edge_weight * edge_term


def segment_loss_touching(
    pred_logits: torch.Tensor,
    segments_cropped: torch.Tensor,
    target_means_full: torch.Tensor,
    weights_full: torch.Tensor,
    balanced: bool = False,
    edge_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Segment-aware loss for cropped training, "touching" semantics.

    A segment stays one segment even when partially outside the crop. For
    each segment that touches the crop:
      * ``pred_mean_local``  = mean(sigmoid(pred)) over the visible pixels
      * ``target_mean_full`` = mean(target) over the **full** segment
        (precomputed on the un-cropped pair, supplied via the cache)
      * weight = full-segment size / extent (also from the cache)

    Args:
        pred_logits: ``(B, 1, H, W)`` raw logits on the cropped window.
        segments_cropped: ``(B, 1, H, W)`` int64 labels on the cropped
            window. IDs reference the FULL segment space (0=bg, 1..N).
        target_means_full: ``(N,)`` float in [0, 1] — cached mean target
            per full segment.
        weights_full: ``(N,)`` float — per-segment weight (sizes or extents
            of the full segment).

    Returns:
        ``(loss, parts)`` with parts ``{'per_segment_err': (M,) for visible
        segments, 'present_count': scalar}``.
    """
    if pred_logits.shape != segments_cropped.shape:
        raise ValueError(
            f"shape mismatch: pred={tuple(pred_logits.shape)} "
            f"segments={tuple(segments_cropped.shape)}")
    device = pred_logits.device
    N = int(weights_full.numel())
    if N == 0:
        zero = torch.zeros((), device=device)
        return zero, {"per_segment_err": torch.zeros(0, device=device),
                      "present_count": zero}

    s = torch.sigmoid(pred_logits).flatten()
    seg = segments_cropped.to(device).flatten()
    tmeans = target_means_full.to(device).float()
    w = weights_full.to(device).float()

    mask = seg > 0
    idx = seg[mask] - 1  # 0..N-1, indexing the FULL segment list
    s_sel = s[mask]

    counts = torch.zeros(N, device=device).scatter_add(
        0, idx, torch.ones_like(s_sel))
    s_sum = torch.zeros(N, device=device).scatter_add(0, idx, s_sel)

    present = counts > 0
    if not present.any():
        zero = torch.zeros((), device=device)
        return zero, {"per_segment_err": torch.zeros(0, device=device),
                      "present_count": zero}
    denom = counts.clamp_min(1.0)
    pred_mean = s_sum / denom
    err = (pred_mean - tmeans).abs()
    err_present = err[present]
    w_present = w[present]
    if balanced:
        tmeans_present = tmeans[present]
        loss = _balance_by_class(err_present, w_present, tmeans_present,
                                 edge_weight=edge_weight)
    else:
        w_sum = w_present.sum().clamp_min(1.0)
        loss = (err_present * w_present).sum() / w_sum
    return loss, {
        "per_segment_err": err_present,
        "present_count": torch.tensor(float(present.sum().item()), device=device),
    }


def segment_loss(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    segments: torch.Tensor,
    weights: torch.Tensor,
    balanced: bool = False,
    edge_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-segment |mean(sigmoid(pred)) - mean(target)|, weighted.

    Args:
        pred_logits: ``(B, 1, H, W)`` raw logits.
        target: same shape, values in ``[0, 1]``.
        segments: ``(B, 1, H, W)`` or ``(H, W)`` int64, 0=bg, 1..N=segment ID
            (same ID space for the whole batch — concatenate via
            ``compute_segments`` per sample and offset if batching).
        weights: ``(N,)`` float tensor, one weight per segment (e.g.
            ``sizes`` for count-weighted, ``extents`` for extent-weighted).

    Returns:
        ``(loss, parts)`` with parts ``{'per_segment_err': (N,) tensor,
        'mean_err': scalar (unweighted)}``.
    """
    if pred_logits.shape != target.shape:
        raise ValueError(
            f"shape mismatch: pred={tuple(pred_logits.shape)} "
            f"target={tuple(target.shape)}")
    device = pred_logits.device
    s = torch.sigmoid(pred_logits).flatten()
    t = target.flatten()
    seg = segments.to(device).flatten()
    w = weights.to(device).float()
    N = int(w.numel())
    if N == 0:
        zero = torch.zeros((), device=device)
        return zero, {"per_segment_err": torch.zeros(0, device=device),
                      "mean_err": zero}

    mask = seg > 0
    idx = seg[mask] - 1  # 0..N-1
    s_sel = s[mask]
    t_sel = t[mask]

    counts = torch.zeros(N, device=device).scatter_add(
        0, idx, torch.ones_like(s_sel))
    s_sum = torch.zeros(N, device=device).scatter_add(0, idx, s_sel)
    t_sum = torch.zeros(N, device=device).scatter_add(0, idx, t_sel)
    denom = counts.clamp_min(1.0)
    t_mean = t_sum / denom
    err = (s_sum / denom - t_mean).abs()

    if balanced:
        loss = _balance_by_class(err, w, t_mean, edge_weight=edge_weight)
    else:
        w_sum = w.sum().clamp_min(1.0)
        loss = (err * w).sum() / w_sum
    return loss, {"per_segment_err": err, "mean_err": err.mean()}


@torch.no_grad()
def hard_pixel_counts(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    target_thr: float = 0.5,
) -> dict[str, int]:
    """Non-differentiable counts of misclassified pixels (for logging).

    A pixel counts as predicted-edge iff ``pred_logits > 0`` (i.e.
    sigmoid > 0.5); a pixel counts as target-edge iff ``target > target_thr``.
    """
    pred_b = pred_logits > 0
    target_b = target > target_thr
    overshoot = int((pred_b & ~target_b).sum().item())
    undershoot = int((~pred_b & target_b).sum().item())
    edge_px = int(target_b.sum().item())
    total = int(target.numel())
    bg_px = total - edge_px
    return {
        "overshoot_px": overshoot,
        "undershoot_px": undershoot,
        "wrong_px": overshoot + undershoot,
        "edge_px": edge_px,
        "bg_px": bg_px,
        "total_px": total,
    }
