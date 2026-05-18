#!/usr/bin/env python3
"""Plot the T/O ratio (and its inverse) per G level from a dbgrg_stats
--levels-need summary file (or stdin).

T/O = pixels_T / pixels_O = target-wanted / model-committed, per level.
  > 1 : model under-commits at this level
  < 1 : model over-commits
  ~ 1 : aligned

The plot is on log Y so both directions are equally visible (a 4×
over-commit and a 4× under-commit look the same size). A horizontal
line at 1.0 marks "perfectly aligned".

Usage:
    python tools/plot_to.py suma.txt              # opens window
    python tools/plot_to.py suma.txt -o to.png    # saves to file
    cat suma.txt | python tools/plot_to.py -      # read stdin
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


ROW_RE = re.compile(r"^\s*(\d+)\s.*\s([\d.]+|inf|—)\s*$")


def parse(stream) -> tuple[list[int], list[float]]:
    levels: list[int] = []
    ratios: list[float] = []
    for line in stream:
        if line.startswith("  level") or line.startswith("=="):
            continue
        # last whitespace-separated token is T/O
        parts = line.strip().split()
        if not parts:
            continue
        try:
            lvl = int(parts[0])
        except ValueError:
            continue
        if lvl < 0 or lvl > 255:
            continue
        tok = parts[-1]
        if tok in ("inf", "—"):
            continue
        try:
            r = float(tok)
        except ValueError:
            continue
        if r <= 0:
            continue
        levels.append(lvl)
        ratios.append(r)
    return levels, ratios


def ascii_chart(levels: list[int], ratios: list[float], width: int) -> None:
    """log-scale text plot of T/O. Left side = over-commit (<1), right
    side = under-commit (>1), center bar = aligned (=1)."""
    logs = [math.log10(r) for r in ratios]
    lo, hi = min(logs), max(logs)
    mag = max(abs(lo), abs(hi))         # symmetric range around 0
    if mag < 0.1:
        mag = 0.5                        # spread very-aligned plots
    half = (width - 12) // 2
    print(f"  log-scale chart  (center = T/O=1; left = over-commit, "
          f"right = under-commit)")
    print(f"  range: {10**(-mag):.3f} … {10**mag:.3f}")
    for lvl, r, lg in zip(levels, ratios, logs):
        cells = int(round(lg / mag * half))
        if cells == 0:
            bar = " " * half + "|" + " " * half
        elif cells > 0:
            bar = " " * half + "|" + "#" * min(cells, half) + " " * (half - min(cells, half))
        else:
            n = min(-cells, half)
            bar = " " * (half - n) + "#" * n + "|" + " " * half
        print(f"  lvl {lvl:3d}  T/O={r:8.3f}  {bar}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=str,
                    help="suma.txt produced by `dbgrg_stats --levels-need` "
                         "on a directory, or '-' for stdin")
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="(matplotlib) save plot to file instead of showing")
    ap.add_argument("--ascii", action="store_true",
                    help="print ASCII chart even if matplotlib is available")
    ap.add_argument("--width", type=int, default=80,
                    help="ASCII chart width (default 80)")
    args = ap.parse_args()

    stream = sys.stdin if args.source == "-" else open(args.source)
    levels, ratios = parse(stream)
    if args.source != "-":
        stream.close()
    if not levels:
        print("no T/O rows parsed", file=sys.stderr)
        return 1

    use_ascii = args.ascii or not HAVE_MPL
    if use_ascii:
        if not HAVE_MPL and not args.ascii:
            print("(matplotlib not available — ASCII fallback. "
                  "`pip install matplotlib` for a real plot.)",
                  file=sys.stderr)
        ascii_chart(levels, ratios, args.width)
        return 0

    inverse = [1.0 / r for r in ratios]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(levels, ratios, "o-", label="T/O  (>1 = model under-commits)",
            color="tab:red", markersize=3, linewidth=1)
    ax.plot(levels, inverse, "o-", label="O/T = 1/(T/O)  (>1 = model over-commits)",
            color="tab:blue", markersize=3, linewidth=1)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.8,
               label="aligned (=1)")
    ax.set_yscale("log")
    ax.set_xlabel("G level (0 = strongest multi-Canny, 254 = weakest)")
    ax.set_ylabel("ratio (log scale)")
    ax.set_title("Per-level model commitment vs target")
    ax.grid(True, which="both", linestyle=":", linewidth=0.5)
    ax.legend(loc="best")
    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=120)
        print(f"saved: {args.out}")
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
