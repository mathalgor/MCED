#!/usr/bin/env python3
"""Train the MCED model on a dataset rooted at <data-root>.

Layout:

    <data-root>/train/{gray,mask}/{real,aug}/<stem>.png
    <data-root>/test/{gray,mask}/<stem>.png            # optional

Loss: soft Jaccard (mced.loss.pixel_loss), the differentiable analog of
the wrong/|union| metric in tools/compare_outlines.py. Optimised with
deep supervision (summed over all 4 multi-scale outputs) unless
``--no-deep-supervision`` is passed.

Saves ``best.pt`` (lowest test loss), ``last.pt`` (last epoch), and a
``log.json`` with per-epoch metrics, into <out-dir>.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mced.config import load_dataset_paths
from mced.dataset import MCEDDataset, seg_collate
from mced.loss import hard_pixel_counts, mse_loss, pixel_loss
from mced.model import MODELS, TEED, count_parameters


LOSS_FNS = {
    "jaccard": pixel_loss,
    "mse":     mse_loss,
}


def _next_patience(p: int) -> int:
    """Grow patience along the sequence 2,3,4,6,8,12,16,24,32,48,64,...
    Alternates ×1.5 (from a power of two) and ×4/3 (to the next power
    of two). Slower than plain doubling so early plateaux still get
    quick retries while late ones earn long pauses."""
    is_pot = p > 0 and (p & (p - 1)) == 0
    return int(round(p * 1.5)) if is_pot else int(round(p * 4 / 3))


def _loss_for(outs: list[torch.Tensor], y: torch.Tensor,
              deep: bool, loss_fn) -> torch.Tensor:
    if deep:
        return sum(loss_fn(o, y)[0] for o in outs)
    return loss_fn(outs[-1], y)[0]


def _epoch(
    model: TEED,
    loader: DataLoader,
    device: str,
    deep: bool,
    opt: torch.optim.Optimizer | None,
    loss_fn,
) -> dict[str, float]:
    is_train = opt is not None
    model.train(is_train)
    loss_sum = 0.0
    n_loss = 0
    n_wrong = n_union = n_total = 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            x = batch["gray"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)

            outs = model(x)
            loss = _loss_for(outs, y, deep, loss_fn)

            if is_train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += float(loss.item())
            n_loss += 1
            hc = hard_pixel_counts(outs[-1], y)
            n_wrong += hc["wrong_px"]
            n_union += hc["union_px"]
            n_total += hc["total_px"]

    hard_loss = (n_wrong / n_union) if n_union > 0 else 0.0
    return {
        "loss": loss_sum / max(1, n_loss),
        "hard_loss": hard_loss,
        "wrong_px": n_wrong,
        "union_px": n_union,
        "total_px": n_total,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=None,
                    help="override dataset root (default: read from mced.toml)")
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
                         "transforms and skip the 20 nearest-neighbour 15° rotations")
    ap.add_argument("--deep-supervision", dest="deep", action="store_true", default=True,
                    help="(default) sum loss over all 4 multi-scale outputs")
    ap.add_argument("--no-deep-supervision", dest="deep", action="store_false",
                    help="optimise only the final fused output")
    ap.add_argument("--save-every", type=int, default=10,
                    help="overwrite last.pt every N epochs (best.pt is saved on improvement)")
    ap.add_argument("--crop-size", type=int, default=512,
                    help="random crop size for training (default 512); "
                         "0 disables cropping (full image, batch must be 1)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="train batch size (eval is always 1, full image)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--loss", choices=list(LOSS_FNS), default="jaccard",
                    help="training loss: jaccard (default; soft IoU "
                         "distance wrong/union) or mse (mean squared "
                         "error between sigmoid(logits) and target)")
    ap.add_argument("--resume", type=Path, default=None,
                    help="continue training from a .pt checkpoint (e.g. "
                         "./ckpt/best.pt or ./ckpt/last.pt). Loads model "
                         "weights; if the checkpoint stores 'epoch' the "
                         "new run starts at epoch+1; if it stores "
                         "'best_hard_loss' that value becomes the bar to "
                         "beat so best.pt is overwritten only on real "
                         "improvement. --epochs is the count of MORE "
                         "epochs to run, not a new total.")
    ap.add_argument("--rollback-on-plateau", action="store_true",
                    help="when training stops improving, reload the in-"
                         "memory best snapshot, re-init Adam, bump the "
                         "RNG seed and try again. Patience starts small "
                         "(--initial-patience, default 1 = rollback after "
                         "the first non-improving epoch) and grows by "
                         "--patience-growth on every consecutive rollback "
                         "that failed to beat best — so first attempts "
                         "are cheap shakes, later attempts wait longer. "
                         "A real improvement resets patience.")
    ap.add_argument("--initial-patience", type=int, default=2,
                    help="(--rollback-on-plateau) epochs without "
                         "improvement before the first rollback. After "
                         "each failed rollback patience grows along "
                         "2,3,4,6,8,12,16,24,32,48,... (alternating "
                         "×1.5 and ×4/3 — slower than plain doubling).")
    ap.add_argument("--max-rollbacks", type=int, default=20,
                    help="(--rollback-on-plateau) hard cap on rollbacks "
                         "per run (after that training continues without "
                         "more rollbacks)")
    ap.add_argument("--model", choices=list(MODELS), default="teed",
                    help="model variant: teed (default, ~58k params) or "
                         "teedup (~220k params; wider channels + 2-layer "
                         "dense block, use when teed saturates)")
    ap.add_argument("--lr-adapt", action="store_true",
                    help="adapt LR per epoch: on no improvement multiply "
                         "by --lr-shrink, on improvement multiply by "
                         "--lr-grow. Capped at the initial --lr (top) and "
                         "--lr-min (bottom). Rollback (if enabled) resets "
                         "LR to the initial value.")
    ap.add_argument("--lr-shrink", type=float, default=0.9,
                    help="(--lr-adapt) per-epoch shrink factor on no improvement")
    ap.add_argument("--lr-grow", type=float, default=1.2,
                    help="(--lr-adapt) per-epoch grow factor on improvement")
    ap.add_argument("--lr-min", type=float, default=None,
                    help="(--lr-adapt) lower bound for LR (default: lr * 0.01)")
    args = ap.parse_args()
    loss_fn = LOSS_FNS[args.loss]

    if args.crop_size == 0 and args.batch_size != 1:
        print(f"--crop-size=0 requires --batch-size=1; forcing batch_size=1",
              file=sys.stderr)
        args.batch_size = 1

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- datasets ----------
    data_root = args.data_root or load_dataset_paths().root
    train_root = data_root / "train"
    test_root = data_root / "test"
    crop = args.crop_size if args.crop_size > 0 else None
    train_ds = MCEDDataset(train_root, splits=tuple(args.splits),
                           crop_size=crop, aug_only_d4=args.aug_only_d4,
                           load_segments=False)
    print(f"train: {len(train_ds)} samples  counts={train_ds.counts()}  "
          f"crop={crop}  batch={args.batch_size}"
          f"{'  aug_only_d4' if args.aug_only_d4 else ''}")

    test_ds = None
    if test_root.is_dir() and (test_root / "gray").is_dir():
        try:
            test_ds = MCEDDataset(test_root, flat=True, load_segments=False)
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
    model_cls = MODELS[args.model]
    model = model_cls().to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"model: {model_cls.__name__}  params={count_parameters(model):,}  "
          f"device={args.device}  deep_supervision={args.deep}  "
          f"lr={args.lr}  loss={args.loss}")

    # ---------- resume ----------
    start_epoch = 1
    best_metric = float("inf")
    log: list[dict] = []
    if args.resume is not None:
        if not args.resume.is_file():
            print(f"--resume: not a file: {args.resume}", file=sys.stderr)
            return 1
        ckpt = torch.load(args.resume, map_location=args.device,
                          weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        if isinstance(ckpt, dict):
            if "epoch" in ckpt:
                start_epoch = int(ckpt["epoch"]) + 1
            if "best_hard_loss" in ckpt:
                best_metric = float(ckpt["best_hard_loss"])
        print(f"resumed: {args.resume}  start_epoch={start_epoch}  "
              f"best_metric={best_metric:.6f}")
        existing_log = args.out_dir / "log.json"
        if existing_log.is_file():
            try:
                with open(existing_log) as f:
                    log = json.load(f)
                print(f"loaded {len(log)} epochs from {existing_log}")
            except Exception as e:
                print(f"could not read existing log {existing_log}: {e}",
                      file=sys.stderr)

    # In-memory snapshot of best weights (for rollback on plateau).
    # If we resumed from best.pt the current model IS that best, so
    # snapshot it now.
    best_state = (copy.deepcopy(model.state_dict())
                  if best_metric != float("inf") else None)
    # "alt" snapshot: best state OBSERVED since the last new best —
    # always strictly worse than best, but typically reached from a
    # different trajectory after a rollback. Reset on every new best.
    alt_state = None
    alt_metric = float("inf")
    no_improve = 0
    rollback_count = 0          # consecutive failed rollbacks; resets on improvement
    total_rollbacks = 0         # monotonic, drives the RNG seed
    patience = max(1, int(args.initial_patience))

    # Per-epoch adaptive LR state.
    current_lr = args.lr
    lr_min = args.lr_min if args.lr_min is not None else args.lr * 0.01

    def _set_lr(lr: float) -> None:
        for pg in opt.param_groups:
            pg["lr"] = lr

    # ---------- train loop ----------
    t_start = time.perf_counter()
    try:
        for epoch in range(start_epoch, start_epoch + args.epochs):
            t0 = time.perf_counter()
            tr = _epoch(model, train_loader, args.device, args.deep, opt,
                        loss_fn)
            ev = (_epoch(model, test_loader, args.device, args.deep, None,
                         loss_fn)
                  if test_loader is not None else None)
            dt = time.perf_counter() - t0

            # best.pt by hard_loss (= wrong/union) on test if available,
            # otherwise train. Compute first so we can mark the log line.
            metric_source = "test" if ev is not None else "train"
            ref = ev if ev is not None else tr
            ev_metric = ref["hard_loss"]
            improved = (ev_metric == ev_metric  # NaN guard
                        and ev_metric < best_metric)

            line = (f"ep {epoch:4d}/{start_epoch + args.epochs - 1}  "
                    f"train loss={tr['loss']:.5f} "
                    f"hard={tr['hard_loss']:.4f} "
                    f"(wrong={tr['wrong_px']} union={tr['union_px']})")
            if ev is not None:
                line += (f"  test loss={ev['loss']:.5f} "
                         f"hard={ev['hard_loss']:.4f} "
                         f"(wrong={ev['wrong_px']} union={ev['union_px']})")
            line += f"  [{dt:.1f}s]"
            if args.lr_adapt:
                line += f"  lr={current_lr:.2e}"
            if improved:
                line += "  <"
            print(line, flush=True)

            log.append({"epoch": epoch, "dt_s": dt, "train": tr, "test": ev})
            if improved:
                best_metric = ev_metric
                best_state = copy.deepcopy(model.state_dict())
                # New best invalidates the alt snapshot — start collecting
                # a fresh "near best from a different trajectory" again.
                alt_state = None
                alt_metric = float("inf")
                no_improve = 0
                # Real improvement: shake aggressively again next time.
                rollback_count = 0
                patience = max(1, int(args.initial_patience))
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch,
                     "best_metric_source": metric_source,
                     "best_hard_loss": ref["hard_loss"],
                     "best_wrong_px": ref["wrong_px"],
                     "best_union_px": ref["union_px"],
                     "args": vars(args)},
                    args.out_dir / "best.pt")
            else:
                no_improve += 1
                # Track the best NON-best state since the last improvement.
                # Used as an alternate rollback target — never equal to
                # best, often from a different basin.
                if ev_metric == ev_metric and ev_metric < alt_metric:
                    alt_metric = ev_metric
                    alt_state = copy.deepcopy(model.state_dict())

            # Adaptive LR: bump on improvement (capped at initial),
            # shrink on no improvement (floored at lr_min).
            if args.lr_adapt:
                if improved:
                    new_lr = min(current_lr * args.lr_grow, args.lr)
                else:
                    new_lr = max(current_lr * args.lr_shrink, lr_min)
                if new_lr != current_lr:
                    current_lr = new_lr
                    _set_lr(current_lr)

            if epoch % args.save_every == 0 or epoch == start_epoch + args.epochs - 1:
                torch.save(
                    {"model": model.state_dict(), "epoch": epoch,
                     "args": vars(args)},
                    args.out_dir / "last.pt")

            # Plateau check: roll back to best, re-init optimiser, bump
            # RNG seed to break determinism, grow patience for next try.
            if (args.rollback_on_plateau
                    and best_state is not None
                    and no_improve >= patience
                    and rollback_count < args.max_rollbacks):
                rollback_count += 1
                total_rollbacks += 1
                # Alternate: odd rollback → best, even → alt (if available
                # and not equal-to-or-better than best, which shouldn't happen).
                use_alt = (alt_state is not None and rollback_count % 2 == 0)
                src_state = alt_state if use_alt else best_state
                src_label = "alt" if use_alt else "best"
                src_metric = alt_metric if use_alt else best_metric
                model.load_state_dict(src_state)
                opt = torch.optim.Adam(model.parameters(), lr=args.lr)
                current_lr = args.lr                      # rollback resets LR
                new_seed = args.seed + 1000 * total_rollbacks + 37
                torch.manual_seed(new_seed)
                no_improve = 0
                patience = max(patience + 1, _next_patience(patience))
                print(f"  [rollback #{rollback_count}] reloaded {src_label} "
                      f"(hard={src_metric:.6f}), seed→{new_seed}, "
                      f"next patience={patience}", flush=True)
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
