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

import torch


def pixel_loss(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable overshoot+undershoot loss.

    Args:
        pred_logits: raw network output, any shape.
        target: same shape as `pred_logits`, values in [0, 1] (binary edge
            masks are the typical use; soft targets work but the
            decomposition is only L1-equivalent when target ∈ {0, 1}).
        reduction: ``"mean"`` (default), ``"sum"`` or ``"none"``.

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
    total = overshoot + undershoot

    if reduction == "mean":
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
    total = int(target.numel())
    return {
        "overshoot_px": overshoot,
        "undershoot_px": undershoot,
        "wrong_px": overshoot + undershoot,
        "total_px": total,
    }
