# MCED — Multi-Canny Edge Detector

Edge-detection network trained on a **multi-level Canny map** (single-channel
gray) instead of RGB. Architecture is derived from
[TEED](https://github.com/xavysp/TEED) (see `/home/andrzej/wazne/gitmy/TEED-varia`
for prior experiments), but the input modality, the target, the loss and the
fundamental learning task are different.

The network is asked to perform a very specific operation: **decide which
connected segments of the multi-Canny map belong to the final outline, and copy
those segments wholesale** — not pixel by pixel.

---

## 1. Differences vs TEED

| Aspect | TEED | MCED |
| --- | --- | --- |
| Input | RGB (3 ch) | Multi-Canny gray map (1 ch) |
| Target | 1-bit outline, white edges on black (0/255) | 1-bit outline, **black edges on white** |
| Tolerance term in loss | yes | **removed** |
| Loss | TEED tracing loss + auxiliaries | pixel overshoot + undershoot (see §4) |
| What the model learns | edge probability per pixel | which **segments** of the input map to keep |

The colour inversion of the target (black-on-white) is a minor change to keep
parity with the way the multi-Canny maps are stored on disk
(`toMultiCanny` writes dark lines on white background unless `--invert` is
passed).

---

## 2. The Multi-Canny input map

The single-channel input is produced by sweeping Canny low-threshold
`low = 1..255` (with `high = 2.5 · low`) over a Gaussian-blurred grayscale of
the source RGB. For every pixel the **darkest** value at which it still survives
hysteresis is recorded, mapped through a log curve over the per-threshold edge
density. The exact algorithm is the C++ reference in
`/home/andrzej/wazne/gitmy/edgeDetect/toMultiCanny` (`Canny.{h,cpp}` +
`main.cpp`).

Reading the output map:

- pixel value **near 0** (dark) — survives even at the highest thresholds:
  a *strong*, confident edge.
- pixel value **around 150–210** — mid-confidence: appears at moderate
  thresholds; this is the **interesting band** the model must learn to
  arbitrate.
- pixel value **near 250** — only barely survives at the very lowest threshold:
  almost certainly noise / texture.
- pixel value **255** (white) — background, never an edge candidate.

Empirical rule of thumb that the training is meant to internalise:

- values **well above 100** (i.e. clearly dark, e.g. 0–~100) → **almost always
  copied** into the outline,
- values **near 250** → **almost never copied**,
- values **150–210** → require an *intelligent* segment-level decision; this is
  what supervision is for.

### 2.1 Calling the C++ generator from Python

The Canny sweep is expensive enough that we don't want to re-implement it in
Python (and we want bit-identical output to the C++ reference). We will expose
`Canny::prepare` / `Canny::buildGrayMapNms` and the `buildGrayMap` driver from
`toMultiCanny/main.cpp` to Python via **nanobind**
(a smaller, faster successor of pybind11 by the same author, Wenzel Jakob).
Reasons:

- bit-identical output to `toMultiCanny` (same OpenCV calls, same rounding),
- per-image call without `fork` + PNG round-trip,
- small surface to bind (one class + one function),
- nanobind keeps the extension binary small and compiles fast.

---

## 3. Dataset layout

```
.
├── test
│   ├── gray            # multi-Canny maps (1 ch, dark-on-white)
│   ├── mask            # reference outlines (1 ch, dark-on-white)
│   └── rgb             # source RGB (reference only, not used by the model)
└── train
    ├── gray
    │   ├── real        # generated from train/rgb by the nanobind binding
    │   └── aug         # offline augmentations of train/gray/real
    ├── mask
    │   ├── real        # hand-curated reference outlines
    │   └── aug         # offline augmentations of train/mask/real
    └── rgb             # source RGB — NOT augmented, only a generation source
```

Pipeline to populate the splits:

1. Start with `train/rgb/` (RGB) and `train/mask/real/` (reference outlines).
   `rgb/` is **never augmented** — it is consumed only once, to produce gray.
2. Run the nanobind multi-Canny generator on `train/rgb/` →
   `train/gray/real/`. Filenames in `gray/real` and `mask/real` are paired by
   stem.
3. Apply **offline augmentations** to each `(gray/real, mask/real)` pair —
   rotations 90° / 180° / 270° and flips H / V, applied **consistently** to
   both members of the pair — and write the results into
   `train/gray/aug/` and `train/mask/aug/`.
4. Training samples are drawn uniformly from `real ∪ aug` (no upweighting).
5. `test/` has no `aug/` split; evaluation is on the un-augmented real data
   only.

The dataset is intentionally tiny for now — the goal is to validate the
approach end-to-end before scaling up.

---

## 4. Loss

The default loss is the simplest count that matches what the user actually
cares about: how many pixels are wrong, split by direction so the optimiser
can balance the two sides.

```
L_pixel = |{ p : pred(p)=edge ∧ target(p)=background }|   # overshoot
        + |{ p : pred(p)=background ∧ target(p)=edge }|   # undershoot
```

No tolerance band (TEED's tolerance term is dropped — segments are either
copied or not, and the targets are clean).

### 4.1 Optional segment-aware variant

Because the operation the network is meant to learn is "copy whole 4-connected
segments of the input map", we will also experiment with a loss whose unit is
the **segment** rather than the pixel:

- run 4-connected flood-fill on the input multi-Canny map (one segment =
  maximal connected component of pixels with the same gray value),
- for each segment compare a *segment-level* statistic between prediction and
  target — e.g. **segment extent** (bounding-box area, or pixel count weighted
  by spatial extent) rather than raw pixel count,
- penalise extent mismatch.

The motivation: under pure pixel loss a large incorrectly-included segment is
penalised proportionally to its size, which is the right signal for area; but
for outline quality, missing or hallucinating *a whole segment* matters
independently of how big it happens to be. The two variants will be compared
empirically.

We pick **4-connectivity** (not 8) on purpose: it splits the multi-Canny map
into finer segments, which gives the model more granular decisions. The
reference outlines were produced with a mixture of 4- and 8-connected
operations, so 4-conn on the input is the conservative choice — any segment
that 8-conn would have merged can still be merged by the model, but not the
other way around.

---

## 5. Architecture

Backbone copied from TEED (`ted.py`) with these adjustments:

- input stem changed from 3 → 1 channel,
- output head produces a single-channel logit map; activation is sigmoid;
  thresholding to {edge, background} happens at inference,
- TEED-specific tolerance term removed from the loss,
- training loop replaced with the pixel / segment loss above.

The current `ted.py`, `loss2.py`, `dataset.py`, `main.py` in this repo are
direct copies from the TEED-varia experiments and will be edited in place
rather than re-created.

---

## 6. Status

- [x] nanobind binding for `Canny` + `buildGrayMap` (bit-identical to C++ `toMultiCanny`)
- [x] `mced-gen-gray` CLI: `train/rgb` → `train/gray/real`
- [x] `mced-augment` CLI: D₄ (7 bit-exact) + 15° rotations (20 nearest), paired gray+mask
- [x] `MCEDDataset`: 1-channel gray input + binary mask, edge=1 convention
- [x] `mced.loss.pixel_loss`: pixel overshoot+undershoot (soft via sigmoid, L1-equivalent on binary target) + `hard_pixel_counts` for logging
- [x] `mced.model.TEED`: ported 1:1 from TEED, input stem 3→1 ch, 58,622 params
- [x] `mced-train` CLI: end-to-end with deep supervision, checkpoints, JSON log
- [x] segment-aware loss variants (`segment-count`, `segment-extent`), selectable via `mced-train --loss`
- [x] `mced-infer` CLI: run trained model on a folder of RGB, write outlines (optional `--segment-postproc` for segment-coherent output)

## 7. Quick start

```bash
# build + install (editable: code changes are picked up immediately)
pip install -e .

# one-time setup: configure dataset path
cp mced.toml.template mced.toml
$EDITOR mced.toml                  # set [dataset].root to your data dir
```

`mced.toml` is git-ignored — each developer keeps their own. All CLIs
below walk up from the cwd looking for it; ``[dataset].root`` is
resolved against the standard layout in §3.

```bash
# generate gray from RGB (both splits, auto from mced.toml)
mced-gen-gray

# offline augmentations (real → aug) for train, both gray and mask sides
mced-augment

# generate only 7 instead of 27 transformations with 12 workers, only masks
mced-augment --only-d4 --jobs 12 --auto-mask

# train (writes best.pt, last.pt, log.json into ./ckpt)
mced-train --out-dir ckpt --epochs 50

# inference on a folder of RGB
mced-infer ./ckpt/best.pt ./some_rgb_dir ./outlines

# (optional) report the natural edge_weight from your data
mced-edge-ratio

# (optional) precompute 4-conn segment cache (only needed for legacy
# segment-aware losses; the default Jaccard loss does NOT need this)
mced-precompute-segments
```

Manual overrides are still supported — pass positional dirs (or
``--data-root`` for ``mced-train``) to bypass the config and process
arbitrary paths.
