"""MCED dataset.

Expects this layout under `root`:

    root/
      gray/
        real/<stem>.png         # multi-Canny maps (dark-on-white)
        aug/<stem>__<tag>.png   # offline augmentations of the real pairs
      mask/
        real/<stem>.png         # reference outlines (dark-on-white)
        aug/<stem>__<tag>.png

For each gray file we require a mask file of the same name in the same
sub-split (real vs aug). All loaded images are converted to **edge=1,
background=0** in float32, so the model and loss work in the natural
"edges are positive" convention regardless of how the files are stored
on disk.

Variable image sizes are supported with `batch_size=1`. For larger
batches you must resize or crop to a fixed size yourself — there is no
runtime augmentation here (everything geometric is offline; the dataset
just reads files).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# Keys whose per-sample tensors have variable length (one entry per
# segment, segment count differs across samples) — must NOT be stacked
# by the collate.
RAGGED_KEYS = ("seg_sizes", "seg_extents", "seg_target_means")


def seg_collate(batch: list[dict]) -> dict:
    """Drop-in collate that batches fixed-shape tensors and keeps
    variable-length per-segment vectors as plain Python lists. Train
    can then loop those keys per-sample while model forward stays on
    the full batch."""
    out: dict = {}
    for k in batch[0].keys():
        values = [item[k] for item in batch]
        if k in RAGGED_KEYS:
            out[k] = values
        elif isinstance(values[0], torch.Tensor):
            out[k] = torch.stack(values, dim=0)
        else:
            out[k] = values
    return out

# Augmentation tags produced by mced-augment. D4 is bit-exact; the rN
# variants are nearest-neighbour 15° rotations.
D4_TAGS = frozenset({"r90", "r180", "r270", "flipH", "flipV", "trans", "atrans"})


def _aug_tag(stem: str) -> str | None:
    """Extract the '__<tag>' suffix from a `<root>__<tag>` aug filename;
    return None if the stem does not contain '__'."""
    if "__" not in stem:
        return None
    return stem.rsplit("__", 1)[1]


@dataclass(frozen=True)
class Sample:
    gray_path: Path
    mask_path: Path
    split: str  # "real" or "aug"


def _list_pairs(gray_dir: Path, mask_dir: Path, split: str) -> list[Sample]:
    if not gray_dir.is_dir() or not mask_dir.is_dir():
        return []
    gray_files = {
        p.stem: p for p in sorted(gray_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    mask_files = {
        p.stem: p for p in sorted(mask_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    common = sorted(set(gray_files) & set(mask_files))
    return [Sample(gray_files[s], mask_files[s], split) for s in common]


def _to_edge_tensor(path: Path) -> torch.Tensor:
    """Load a uint8 PNG saved as dark-on-white, return torch.float32
    tensor of shape (1, H, W) with edge=1.0, background=0.0."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    arr = (255.0 - img.astype(np.float32)) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _load_seg_cache(gray_path: Path) -> dict | None:
    """Return {'labels','sizes','extents','target_means'} or None if not cached."""
    p = gray_path.with_suffix(".seg.npz")
    if not p.exists():
        return None
    with np.load(p) as z:
        return {
            "labels": z["labels"],
            "sizes": z["sizes"],
            "extents": z["extents"],
            "target_means": z["target_means"],
        }


def _random_crop_pair(
    gray: torch.Tensor, mask: torch.Tensor, size: int,
    seg_labels: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray | None]:
    """Random crop to ``size`` x ``size`` on both members of the pair.

    If the image is smaller than ``size`` on any axis, scale up
    proportionally with nearest-neighbour interpolation first (no
    boundary artefacts on the 1-bit mask, segment values on gray remain
    valid). Same transform on both."""
    _, h, w = gray.shape
    if h < size or w < size:
        scale = max(size / h, size / w)
        new_h = max(int(round(h * scale)), size)
        new_w = max(int(round(w * scale)), size)
        g_np = cv2.resize(gray.squeeze(0).numpy(), (new_w, new_h),
                          interpolation=cv2.INTER_NEAREST)
        m_np = cv2.resize(mask.squeeze(0).numpy(), (new_w, new_h),
                          interpolation=cv2.INTER_NEAREST)
        gray = torch.from_numpy(g_np).unsqueeze(0)
        mask = torch.from_numpy(m_np).unsqueeze(0)
        if seg_labels is not None:
            seg_labels = cv2.resize(seg_labels, (new_w, new_h),
                                    interpolation=cv2.INTER_NEAREST)
        h, w = new_h, new_w
    top = int(torch.randint(0, h - size + 1, (1,)).item())
    left = int(torch.randint(0, w - size + 1, (1,)).item())
    gray = gray[:, top:top + size, left:left + size].contiguous()
    mask = mask[:, top:top + size, left:left + size].contiguous()
    if seg_labels is not None:
        seg_labels = np.ascontiguousarray(
            seg_labels[top:top + size, left:left + size])
    return gray, mask, seg_labels


class MCEDDataset(Dataset):
    """Paired (gray, mask) dataset for MCED training/eval."""

    def __init__(
        self,
        root: str | Path,
        splits: Iterable[str] = ("real", "aug"),
        flat: bool = False,
        crop_size: int | None = None,
        aug_only_d4: bool = False,
        load_segments: bool = False,
    ) -> None:
        """If ``flat=True``, expects ``root/gray`` and ``root/mask`` directly
        (the layout of ``test/``). Otherwise expects the train layout
        ``root/gray/{real,aug}`` etc., and reads the requested ``splits``."""
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"dataset root does not exist: {root}")
        self.root = root
        self.splits = ("flat",) if flat else tuple(splits)
        self.crop_size = crop_size
        self.load_segments = load_segments

        samples: list[Sample] = []
        if flat:
            samples.extend(_list_pairs(root / "gray", root / "mask", "flat"))
        else:
            for split in self.splits:
                if split not in ("real", "aug"):
                    raise ValueError(f"unknown split: {split!r}")
                pairs = _list_pairs(
                    root / "gray" / split, root / "mask" / split, split)
                if split == "aug" and aug_only_d4:
                    pairs = [p for p in pairs
                             if _aug_tag(p.gray_path.stem) in D4_TAGS]
                samples.extend(pairs)
        if not samples:
            raise RuntimeError(
                f"no paired samples found under {root} for splits={self.splits}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in self.splits}
        for s in self.samples:
            out[s.split] += 1
        return out

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        gray = _to_edge_tensor(s.gray_path)
        mask = _to_edge_tensor(s.mask_path)
        if gray.shape != mask.shape:
            raise RuntimeError(
                f"shape mismatch for {s.gray_path.name}: "
                f"gray={tuple(gray.shape)} mask={tuple(mask.shape)}")

        seg_cache = _load_seg_cache(s.gray_path) if self.load_segments else None
        seg_labels = seg_cache["labels"] if seg_cache is not None else None

        if self.crop_size is not None:
            gray, mask, seg_labels = _random_crop_pair(
                gray, mask, self.crop_size, seg_labels)

        out: dict = {
            "gray": gray,                         # (1, H, W) float32, edges=1
            "mask": mask,                         # (1, H, W) float32, edges=1
            "name": s.gray_path.stem,
            "split": s.split,
        }
        if seg_cache is not None:
            # Touching-segment training: labels keep referring to the FULL
            # segment space; sizes/extents/target_means are for the full
            # segments (so a partial segment in the crop is still judged
            # against its full ground truth).
            out["seg_labels"] = torch.from_numpy(
                seg_labels.astype(np.int64)).unsqueeze(0)         # (1,H,W)
            out["seg_sizes"] = torch.from_numpy(
                seg_cache["sizes"].astype(np.int64))              # (N,)
            out["seg_extents"] = torch.from_numpy(
                seg_cache["extents"].astype(np.int64))            # (N,)
            out["seg_target_means"] = torch.from_numpy(
                seg_cache["target_means"].astype(np.float32))     # (N,)
        return out
