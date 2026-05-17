#!/usr/bin/env python3
"""Train the MCED model on a dataset rooted at <data-root>.

Expects the layout:

    <data-root>/train/{gray,mask}/{real,aug}/<stem>.png
    <data-root>/test/{gray,mask}/<stem>.png            # optional

The dataset is loaded with the offline-only augmentation pipeline
(`mced-gen-gray`, `mced-augment`); there is no runtime augmentation.

Loss: pixel overshoot + undershoot (mced.loss.pixel_loss), summed over
all four multi-scale outputs by default (deep supervision); pass
``--no-deep-supervision`` to optimise only the final fused output.

Saves ``best.pt`` (lowest test wrong-pixel rate), ``last.pt`` (last
epoch), and a ``log.json`` with per-epoch metrics, into <out-dir>.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mced.dataset import MCEDDataset, seg_collate
from mced.loss import (
    compute_segments,
    hard_pixel_counts,
    pixel_loss,
    segment_loss,
    segment_loss_touching,
)
from mced.model import TEED, count_parameters


LOSS_CHOICES = ("pixel", "segment-count", "segment-extent")


def _one_loss(
    pred: torch.Tensor, y: torch.Tensor,
    loss_type: str, seg_ctx: tuple | None, balanced: bool,
    touching_ctx: tuple | None, gray_mask: torch.Tensor | None,
    edge_weight: float, edge_pct_norm: bool,
    gray_strength: torch.Tensor | None,
    strength_shape: str,
    strength_power: float,
) -> torch.Tensor:
    if loss_type == "pixel":
        return pixel_loss(pred, y, balanced=balanced, mask=gray_mask,
                          edge_weight=edge_weight,
                          edge_pct_norm=edge_pct_norm,
                          gray_strength=gray_strength,
                          strength_shape=strength_shape,
                          strength_power=strength_power)[0]
    if touching_ctx is not None:
        labels, target_means, sizes, extents = touching_ctx
        weights = sizes if loss_type == "segment-count" else extents
        return segment_loss_touching(
            pred, labels, target_means, weights.float(),
            balanced=balanced, edge_weight=edge_weight)[0]
    segments, sizes, extents = seg_ctx
    weights = sizes if loss_type == "segment-count" else extents
    return segment_loss(pred, y, segments, weights.float(),
                        balanced=balanced, edge_weight=edge_weight)[0]


def _loss_for(
    outs: list[torch.Tensor], y: torch.Tensor, deep: bool,
    loss_type: str, seg_ctx: tuple | None, balanced: bool,
    touching_ctx: tuple | None, gray_mask: torch.Tensor | None,
    edge_weight: float, edge_pct_norm: bool,
    gray_strength: torch.Tensor | None,
    strength_shape: str,
    strength_power: float,
) -> torch.Tensor:
    if deep:
        return sum(_one_loss(o, y, loss_type, seg_ctx, balanced,
                             touching_ctx, gray_mask, edge_weight,
                             edge_pct_norm, gray_strength, strength_shape,
                             strength_power)
                   for o in outs)
    return _one_loss(outs[-1], y, loss_type, seg_ctx, balanced,
                     touching_ctx, gray_mask, edge_weight, edge_pct_norm,
                     gray_strength, strength_shape, strength_power)


def _epoch(
    model: TEED,
    loader: DataLoader,
    device: str,
    deep: bool,
    opt: torch.optim.Optimizer | None,
    loss_type: str,
    balanced: bool,
    gate_by_gray: bool,
    edge_weight: float,
    edge_pct_norm: bool,
    strength_weighted: bool,
    strength_shape: str,
    strength_power: float,
) -> dict[str, float]:
    is_train = opt is not None
    model.train(is_train)
    n_loss = n_wrong = n_total = n_over = n_under = 0
    n_edge = n_bg = 0
    loss_sum = 0.0
    needs_seg = loss_type != "pixel"
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            x = batch["gray"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            B = x.shape[0]

            gray_mask_batch = None
            if loss_type == "pixel" and gate_by_gray:
                gray_mask_batch = (x > 0).to(x.dtype)
            gray_strength_batch = x if (loss_type == "pixel" and strength_weighted) else None

            outs = model(x)

            if needs_seg:
                # Per-sample loss loop (ragged seg vectors). Forward stays
                # batched; per-sample backward graphs are summed.
                losses = []
                cached = "seg_labels" in batch
                for b in range(B):
                    if cached:
                        labels_b = batch["seg_labels"][b:b + 1].to(device)
                        tmeans_b = batch["seg_target_means"][b].to(device)
                        sizes_b = batch["seg_sizes"][b].to(device)
                        extents_b = batch["seg_extents"][b].to(device)
                        touching_b = (labels_b, tmeans_b, sizes_b, extents_b)
                        seg_b = None
                    else:
                        seg_t, sizes_b, extents_b = compute_segments(x[b, 0])
                        seg_t = seg_t.unsqueeze(0).unsqueeze(0).to(device)
                        seg_b = (seg_t, sizes_b.to(device), extents_b.to(device))
                        touching_b = None
                    outs_b = [o[b:b + 1] for o in outs]
                    y_b = y[b:b + 1]
                    losses.append(_loss_for(
                        outs_b, y_b, deep, loss_type, seg_b, balanced,
                        touching_b, None, edge_weight, edge_pct_norm, None,
                        strength_shape, strength_power))
                loss = sum(losses) / B
            else:
                loss = _loss_for(outs, y, deep, loss_type, None, balanced,
                                 None, gray_mask_batch, edge_weight,
                                 edge_pct_norm, gray_strength_batch,
                                 strength_shape, strength_power)

            if is_train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += float(loss.item())
            n_loss += 1
            hc = hard_pixel_counts(outs[-1], y)
            n_wrong += hc["wrong_px"]
            n_over += hc["overshoot_px"]
            n_under += hc["undershoot_px"]
            n_total += hc["total_px"]
            n_edge += hc["edge_px"]
            n_bg += hc["bg_px"]
    # Balanced wrong rate: 0.5 * (false-positive rate over bg
    # + false-negative rate over edges). Insensitive to class imbalance
    # so "predict bg everywhere" gives ~0.5 rather than the misleading
    # tiny wrong_pct.
    over_rate = n_over / max(1, n_bg)
    under_rate = n_under / max(1, n_edge)
    wrong_bal = 0.5 * (over_rate + under_rate) if n_edge > 0 and n_bg > 0 \
        else float("nan")
    return {
        "loss": loss_sum / max(1, n_loss),
        "wrong_px": n_wrong,
        "overshoot_px": n_over,
        "undershoot_px": n_under,
        "total_px": n_total,
        "edge_px": n_edge,
        "bg_px": n_bg,
        "wrong_pct": 100.0 * n_wrong / max(1, n_total),
        "wrong_bal": wrong_bal,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True,
                    help="dataset root containing train/ and (optionally) test/")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="where to save checkpoints and log")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--splits", nargs="+", default=["real", "aug"],
                    choices=["real", "aug"], help="train splits to use")
    ap.add_argument("--aug-only-d4", action="store_true",
                    help="when loading aug/, keep only the 7 bit-exact D4 "
                         "transforms (r90/r180/r270 + flipH/V + trans/atrans) "
                         "and skip the 20 nearest-neighbour 15° rotations. "
                         "Useful if the 15° staircase mask is biasing the "
                         "model toward over-prediction")
    ap.add_argument("--deep-supervision", dest="deep", action="store_true", default=True,
                    help="(default) sum loss over all 4 multi-scale outputs")
    ap.add_argument("--no-deep-supervision", dest="deep", action="store_false",
                    help="optimise only the final fused output")
    ap.add_argument("--loss", choices=LOSS_CHOICES, default="pixel",
                    help="loss to optimise: pixel (default), segment-count, segment-extent")
    ap.add_argument("--balanced", dest="balanced", action="store_true", default=True,
                    help="(default) class-balance the loss so edges and "
                         "background contribute equally. Pixel loss: split "
                         "overshoot/undershoot by N_bg / N_edge. Segment "
                         "loss: split segments into edge / bg by target_mean")
    ap.add_argument("--unbalanced", dest="balanced", action="store_false",
                    help="raw sum — collapses to 'predict bg' on sparse data")
    ap.add_argument("--edge-weight", type=float, default=1.0,
                    help="(balanced losses only) multiplier on the edge "
                         "class term. 1.0 = fully balanced (default); "
                         "<1.0 = less aggressive (e.g. 0.3 pushes the "
                         "model toward fewer / cleaner edges); >1.0 = "
                         "more aggressive")
    ap.add_argument("--strength-shape", choices=["linear", "inverse"],
                    default="linear",
                    help="weight function for --strength-weighted. linear "
                         "uses (1-g, g) — flat near g=0. inverse uses "
                         "1/(g+0.05) and 1/(1-g+0.05), capped at 20× — "
                         "differentiates dramatically at low g (weak edges "
                         "are exponentially more numerous)")
    ap.add_argument("--strength-power", type=float, default=1.0,
                    help="raise the strength weights to this power. K=1 "
                         "(default) = inverse just statistically equalises "
                         "levels. K=2 = inverse^2: max weight goes from 20 "
                         "to 400, pushes hard against weak overshoot. K<1 "
                         "softens the curve.")
    ap.add_argument("--strength-weighted", action="store_true",
                    help="(pixel loss only) weight per-pixel loss by edge "
                         "strength from gray map: undershoot ×= gray (miss "
                         "a strong edge is costly), overshoot ×= (1-gray) "
                         "(adding a weak / out-of-gray pixel is costly). "
                         "Targets the failure mode where the model fills "
                         "in many weak edges instead of the few strong ones")
    ap.add_argument("--edge-pct-norm", action="store_true",
                    help="(pixel loss only) third normalization mode: both "
                         "overshoot and undershoot divided by N_edge. "
                         "Symmetric in '% of target': 1.0 means exceeding "
                         "(or missing) the outline by 100%%. Overshoot can "
                         "blow up to N_bg/N_edge, so this naturally pushes "
                         "the model away from noisy over-prediction. "
                         "Mutually exclusive with --balanced / --unbalanced")
    ap.add_argument("--gate-by-gray", action="store_true",
                    help="(pixel loss only) mask the loss to pixels inside "
                         "multi-Canny gray segments (gray > 0). Aligns "
                         "training with `mced-infer --segment-postproc` "
                         "which only outputs inside gray segments")
    ap.add_argument("--save-every", type=int, default=10,
                    help="overwrite last.pt every N epochs (best.pt is saved on improvement)")
    ap.add_argument("--crop-size", type=int, default=512,
                    help="random crop size for training (default 512); "
                         "0 disables cropping (full image, batch must be 1)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="train batch size (eval is always 1, full image)")
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    if args.crop_size == 0 and args.batch_size != 1:
        print(f"--crop-size=0 requires --batch-size=1; forcing batch_size=1",
              file=sys.stderr)
        args.batch_size = 1
    # Segment-aware losses use ragged per-sample seg vectors; loss is
    # computed per-sample inside the batch loop, but model forward stays
    # batched.

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- datasets ----------
    train_root = args.data_root / "train"
    test_root = args.data_root / "test"
    crop = args.crop_size if args.crop_size > 0 else None
    load_segments = args.loss != "pixel"
    train_ds = MCEDDataset(train_root, splits=tuple(args.splits),
                           crop_size=crop, aug_only_d4=args.aug_only_d4,
                           load_segments=load_segments)
    print(f"train: {len(train_ds)} samples  counts={train_ds.counts()}  "
          f"crop={crop}  batch={args.batch_size}"
          f"{'  aug_only_d4' if args.aug_only_d4 else ''}")

    test_ds = None
    if test_root.is_dir() and (test_root / "gray").is_dir():
        try:
            test_ds = MCEDDataset(test_root, flat=True,
                                  load_segments=load_segments)
            print(f"test:  {len(test_ds)} samples")
        except RuntimeError as e:
            print(f"test:  skipped ({e})")
    else:
        print("test:  not found, skipping evaluation")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(args.device == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=seg_collate)
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False, num_workers=args.num_workers,
        pin_memory=(args.device == "cuda"),
        collate_fn=seg_collate) if test_ds is not None else None

    # ---------- model ----------
    model = TEED().to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"model: TEED  params={count_parameters(model):,}  device={args.device}  "
          f"deep_supervision={args.deep}  lr={args.lr}  loss={args.loss}"
          f"{' (edge-pct-norm)' if (args.edge_pct_norm and args.loss == 'pixel') else (' (balanced)' if args.balanced else '')}"
          f"{f' edge_weight={args.edge_weight}' if (args.edge_weight != 1.0) else ''}"
          f"{' [gate-by-gray]' if (args.gate_by_gray and args.loss == 'pixel') else ''}"
          f"{f' [strength-weighted:{args.strength_shape}^{args.strength_power}]' if (args.strength_weighted and args.loss == 'pixel') else ''}")

    # ---------- train loop ----------
    log: list[dict] = []
    best_metric = float("inf")
    t_start = time.perf_counter()
    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            tr = _epoch(model, train_loader, args.device, args.deep, opt,
                        args.loss, args.balanced, args.gate_by_gray,
                        args.edge_weight, args.edge_pct_norm,
                        args.strength_weighted, args.strength_shape,
                        args.strength_power)
            ev = _epoch(model, test_loader, args.device, args.deep, None,
                        args.loss, args.balanced, args.gate_by_gray,
                        args.edge_weight, args.edge_pct_norm,
                        args.strength_weighted, args.strength_shape,
                        args.strength_power) \
                if test_loader is not None else None
            dt = time.perf_counter() - t0

            line = (f"ep {epoch:4d}/{args.epochs}  "
                    f"train loss={tr['loss']:.5f} "
                    f"wrong={tr['wrong_pct']:.2f}%/bal={tr['wrong_bal']:.3f} "
                    f"(o={tr['overshoot_px']} u={tr['undershoot_px']})")
            if ev is not None:
                line += (f"  test loss={ev['loss']:.5f} "
                         f"wrong={ev['wrong_pct']:.2f}%/bal={ev['wrong_bal']:.3f} "
                         f"(o={ev['overshoot_px']} u={ev['undershoot_px']})")
            line += f"  [{dt:.1f}s]"
            print(line, flush=True)

            log.append({"epoch": epoch, "dt_s": dt, "train": tr, "test": ev})

            # best.pt by class-balanced wrong rate (insensitive to
            # imbalance). Prefer test wrong_bal when a test set exists;
            # otherwise fall back to train wrong_bal so we still capture
            # the pre-collapse sweet spot. Train fallback is more
            # overfit-prone but vastly better than only saving last.pt.
            metric_source = "test" if ev is not None else "train"
            ref = ev if ev is not None else tr
            ev_metric = ref["wrong_bal"]
            improved = (
                ev_metric == ev_metric  # NaN guard
                and ev_metric < best_metric
            )
            if improved:
                best_metric = ev_metric
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch,
                     "best_metric_source": metric_source,
                     "best_wrong_bal": ref["wrong_bal"],
                     "best_wrong_px": ref["wrong_px"],
                     "args": vars(args)},
                    args.out_dir / "best.pt")
            if epoch % args.save_every == 0 or epoch == args.epochs:
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch,
                     "args": vars(args)},
                    args.out_dir / "last.pt")
    except KeyboardInterrupt:
        print("\ninterrupted — saving last.pt", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "args": vars(args)}, args.out_dir / "last.pt")
    finally:
        with open(args.out_dir / "log.json", "w") as f:
            json.dump(log, f, indent=2)
        total = time.perf_counter() - t_start
        print(f"done. total={total:.1f}s  log={args.out_dir/'log.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
