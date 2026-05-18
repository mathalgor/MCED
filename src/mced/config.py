"""Project configuration loaded from ``mced.toml``.

The config file is a small TOML document placed at the project root (or
any parent of the cwd). It is **git-ignored** — copy
``mced.toml.template`` to ``mced.toml`` and edit the dataset path.

Schema (only the dataset section is used today):

    [dataset]
    root = "/absolute/path/to/mced-data"

The directory pointed to by ``[dataset].root`` must follow the standard
layout (see README §3): ``train/{rgb, gray/{real, aug}, mask/{real,
aug}}`` and optionally ``test/{rgb, gray, mask}``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib                          # Python 3.11+
except ImportError:                         # pragma: no cover
    import tomli as tomllib                 # type: ignore[no-redef]

CONFIG_NAME = "mced.toml"


def _find_config(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` (default: cwd) looking for mced.toml."""
    here = (start or Path.cwd()).resolve()
    for d in [here, *here.parents]:
        p = d / CONFIG_NAME
        if p.is_file():
            return p
    return None


@dataclass(frozen=True)
class DatasetPaths:
    """Standard MCED dataset layout, derived from ``[dataset].root``."""
    root: Path

    @property
    def train_rgb(self)        -> Path: return self.root / "train" / "rgb"
    @property
    def train_gray_real(self)  -> Path: return self.root / "train" / "gray" / "real"
    @property
    def train_gray_aug(self)   -> Path: return self.root / "train" / "gray" / "aug"
    @property
    def train_mask_real(self)  -> Path: return self.root / "train" / "mask" / "real"
    @property
    def train_mask_aug(self)   -> Path: return self.root / "train" / "mask" / "aug"
    @property
    def test_rgb(self)         -> Path: return self.root / "test" / "rgb"
    @property
    def test_gray(self)        -> Path: return self.root / "test" / "gray"
    @property
    def test_mask(self)        -> Path: return self.root / "test" / "mask"


def load_dataset_paths() -> DatasetPaths:
    """Read ``mced.toml`` and return the resolved dataset paths.

    Exits the process with a helpful message if the file is missing or
    malformed — the CLIs assume a usable config and shouldn't continue
    without it.
    """
    cfg_path = _find_config()
    if cfg_path is None:
        sys.exit(
            f"error: {CONFIG_NAME} not found in cwd or any parent.\n"
            f"       Copy {CONFIG_NAME}.template to {CONFIG_NAME} and "
            f"set [dataset].root to your dataset directory.")
    try:
        with open(cfg_path, "rb") as f:
            cfg = tomllib.load(f)
    except OSError as e:
        sys.exit(f"error: cannot read {cfg_path}: {e}")
    try:
        root_str = cfg["dataset"]["root"]
    except (KeyError, TypeError):
        sys.exit(f"error: {cfg_path} is missing [dataset].root")
    root = Path(str(root_str)).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"error: [dataset].root in {cfg_path} is not a directory: {root}")
    return DatasetPaths(root=root)
