#!/usr/bin/env python3
"""Convert Matlab .mat edge / boundary files to dark-on-white PNG.

Works on UDED, BSDS500-style and most edge-detection ground-truth
``.mat`` files. The script:

  1. Loads the .mat with scipy.io.loadmat.
  2. Picks the largest 2-D numeric array as the edge map (skipping
     scipy bookkeeping keys ``__header__`` / ``__version__`` /
     ``__globals__``). Override with ``--key NAME`` if guessing wrong.
  3. Normalises to [0, 1] (treating max as edge=1) and writes a
     dark-on-white PNG: edge pixels → 0 (black), bg → 255 (white).
     Pass ``--keep-orientation`` if the source already stores
     dark=edge and you don't want the inversion.

BSDS500 / Multicue files are cell arrays of structs (`groundTruth`
with multiple human annotators). In that case the script picks the
first annotator's ``Boundaries`` field, unless ``--annotator N`` is
given. Use ``--list`` to see what's inside without writing.

Usage:

    python tools/mat_to_png.py <in> <out>
        [--key NAME] [--annotator N] [--keep-orientation] [--list]

`in` and `out` may be files or directories (paired by stem).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    from scipy.io import loadmat
except ImportError:
    sys.exit("error: scipy is required — `pip install scipy`")


PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 7]
SCIPY_META = {"__header__", "__version__", "__globals__"}


def _extract_edge_map(mat: dict, key: str | None,
                      annotator: int) -> np.ndarray | None:
    """Return a 2-D float array in [0, 1] (edge=1) or None."""
    if key is not None:
        if key not in mat:
            print(f"  no key '{key}' in mat; available: "
                  f"{sorted(k for k in mat if k not in SCIPY_META)}",
                  file=sys.stderr)
            return None
        candidates = [(key, mat[key])]
    else:
        candidates = [(k, v) for k, v in mat.items() if k not in SCIPY_META]

    for name, obj in candidates:
        arr = _unpack(obj, annotator)
        if arr is not None:
            return arr, name
    return None


EDGE_FIELDS = ("Boundaries", "boundaries", "Segmentation", "segmentation",
               "edge_map", "edge", "edges", "gt", "label")


def _unpack(obj, annotator: int):
    """Recursively dig out a numeric 2-D array from Matlab-ish containers."""
    if isinstance(obj, np.ndarray):
        # Numeric 2-D: take it
        if obj.ndim == 2 and obj.dtype.kind in "fiub":
            return _to_unit(obj)
        # 3-D with singleton: squeeze to 2-D
        if obj.ndim == 3 and obj.dtype.kind in "fiub" and 1 in obj.shape:
            return _to_unit(obj.reshape(obj.shape[0], obj.shape[1]))
        # Wrapper shapes like (1,1) holding the real array
        if obj.dtype != object and obj.size and obj.ndim > 2:
            sq = np.squeeze(obj)
            if sq.ndim == 2 and sq.dtype.kind in "fiub":
                return _to_unit(sq)
        # Object array (struct array, cell array). Recurse.
        if obj.dtype == object:
            flat = obj.flatten()
            # If a single annotator slot, just dig into it
            if flat.size == 1:
                return _unpack(flat[0], annotator)
            # Multiple annotators: pick the requested one
            if annotator >= flat.size:
                return None
            return _unpack(flat[annotator], annotator)
        return None

    # struct_as_record=True → numpy.void with dtype.names
    if hasattr(obj, "dtype") and getattr(obj.dtype, "names", None):
        field_names = obj.dtype.names
        get = lambda f: obj[f]
    # struct_as_record=False → scipy.io.matlab.mat_struct with _fieldnames
    elif hasattr(obj, "_fieldnames"):
        field_names = obj._fieldnames
        get = lambda f: getattr(obj, f)
    else:
        return None

    for field in EDGE_FIELDS:
        if field in field_names:
            sub = _unpack(get(field), annotator)
            if sub is not None:
                return sub
    for field in field_names:
        sub = _unpack(get(field), annotator)
        if sub is not None:
            return sub
    return None


def _to_unit(arr: np.ndarray) -> np.ndarray:
    """Normalise to [0, 1] float64 with edge=high (max=1)."""
    a = arr.astype(np.float64)
    mx = float(a.max())
    if mx <= 0:
        return a                                # all zeros — nothing to do
    return a / mx


def _list_keys(mat: dict) -> None:
    for k, v in mat.items():
        if k in SCIPY_META:
            continue
        shape = getattr(v, "shape", "?")
        dtype = getattr(v, "dtype", "?")
        extra = ""
        if hasattr(v, "dtype") and v.dtype == object:
            extra = f"  (object array, possibly nested structs)"
        print(f"  {k!r}  shape={shape}  dtype={dtype}{extra}")


def process_one(in_path: Path, out_path: Path, key: str | None,
                annotator: int, keep_orientation: bool,
                list_only: bool) -> bool:
    try:
        mat = loadmat(str(in_path), squeeze_me=True, struct_as_record=False)
    except Exception as e:
        print(f"[fail] {in_path.name}: {e}", file=sys.stderr)
        return False

    if list_only:
        print(f"== {in_path.name} ==")
        _list_keys(mat)
        return True

    result = _extract_edge_map(mat, key, annotator)
    if result is None:
        print(f"[skip] {in_path.name}: no usable 2-D edge map found "
              f"— try --list to inspect", file=sys.stderr)
        return False
    arr01, picked = result
    edge_u8 = np.round(np.clip(arr01, 0.0, 1.0) * 255).astype(np.uint8)
    out = edge_u8 if keep_orientation else (255 - edge_u8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), out, PNG_PARAMS):
        print(f"[fail] write: {out_path}", file=sys.stderr)
        return False
    print(f"{in_path.name} -> {out_path.name}  "
          f"(key={picked!r}, shape={arr01.shape})")
    return True


def _iter_pairs(src: Path, dst: Path):
    if src.is_file():
        yield src, dst
        return
    if not src.is_dir():
        print(f"in is not a file or dir: {src}", file=sys.stderr)
        return
    for f in sorted(src.iterdir()):
        if f.is_file() and f.suffix.lower() == ".mat":
            yield f, dst / f"{f.stem}.png"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inp", type=Path, help=".mat file or directory")
    ap.add_argument("out", type=Path, nargs="?",
                    help="output png file or directory "
                         "(omit when using --list)")
    ap.add_argument("--key", type=str, default=None,
                    help="pick a specific .mat variable (default: guess)")
    ap.add_argument("--annotator", type=int, default=0,
                    help="for BSDS-style multi-annotator GT, which one "
                         "to use (0-indexed; default 0)")
    ap.add_argument("--keep-orientation", action="store_true",
                    help="don't invert: write edge=bright on dark bg "
                         "(default: convert to dark-on-white as MCED expects)")
    ap.add_argument("--list", action="store_true",
                    help="just print the .mat variable structure, "
                         "don't write any PNG")
    args = ap.parse_args()

    if not args.list and args.out is None:
        ap.error("out is required unless --list is given")
    if args.list and args.inp.is_dir() and args.out is None:
        args.out = Path("/dev/null")            # placeholder, not used

    ok = fail = 0
    for src, dst in _iter_pairs(args.inp, args.out or Path("/dev/null")):
        success = process_one(src, dst, args.key, args.annotator,
                              args.keep_orientation, args.list)
        if success:
            ok += 1
        else:
            fail += 1
    if ok == 0 and fail == 0:
        print("no .mat files found", file=sys.stderr)
        return 1
    if not args.list:
        print(f"Done. OK: {ok}, errors: {fail}")
    return 0 if fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
