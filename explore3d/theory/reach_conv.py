"""Reach of scan families on city maps with and without the depthwise convolution that precedes the scan.

One block = (optional) depthwise convolution of radius r, then one scan layer of family F, inside the free space Omega.
With the convolution, a block first moves the dependence to any free site within Chebyshev distance r (the scan reads
its input only on Omega), then extends it by one F-piece. Link distances are computed by iterating these closures from
the goal; the plain version is checked against the 0-1 BFS of citymap.py (axis: turns + 1, all orthants: switches + 1).
  python explore3d/theory/reach_conv.py --data /data/datasets/citymap/mixed_064_moore_c16.npz --r 1
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from citymap import load  # noqa: E402


def shift(a, dy, dx):
    out = np.zeros_like(a)
    H, W = a.shape
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = a[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def ray(S, free, dy, dx):
    R = S.copy()
    while True:
        new = R | (shift(R, dy, dx) & free)
        if (new == R).all():
            return R
        R = new


def orthant(S, free, sy, sx):
    R = S.copy()
    while True:
        new = R | ((shift(R, sy, 0) | shift(R, 0, sx)) & free)
        if (new == R).all():
            return R
        R = new


def closure(S, free, fam):
    if fam == "axis":
        return ray(S, free, 1, 0) | ray(S, free, -1, 0) | ray(S, free, 0, 1) | ray(S, free, 0, -1)
    if fam == "pair":
        return orthant(S, free, 1, 1) | orthant(S, free, -1, -1)
    return orthant(S, free, 1, 1) | orthant(S, free, 1, -1) | orthant(S, free, -1, 1) | orthant(S, free, -1, -1)


def dilate(S, free, r):
    R = S.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            R |= shift(S, dy, dx)
    return R & free


def link_map(free, g, fam, r, max_l=12):
    lam = np.full(free.shape, -1, np.int16)
    S = np.zeros(free.shape, bool)
    S[g] = True
    lam[g] = 0
    for l in range(1, max_l + 1):
        S = closure(dilate(S, free, r) if r else S, free, fam)
        lam[(lam < 0) & S] = l
    return lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/datasets/citymap/mixed_064_moore_c16.npz")
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--out", default="runs_theory/reach_conv.json")
    args = ap.parse_args()
    free, goal, _ = load(args.data)[2]
    ev = np.load(Path(args.data).with_name("citymap_eval_v1.npz"))
    starts, turns, switches = ev["starts2"], ev["turns2"], ev["switches2"]
    lam = {f"{fam}_r{r}": [] for fam in ("axis", "pair", "all") for r in (0, args.r)}
    mism = {"axis": 0, "all": 0}
    for i in range(len(free)):
        fr = free[i] > 0
        g = tuple(int(v) for v in np.argwhere(goal[i] > 0)[0])
        maps = {f"{fam}_r{r}": link_map(fr, g, fam, r) for fam in ("axis", "pair", "all") for r in (0, args.r)}
        for s in map(tuple, starts[i].tolist()):
            for k, m in maps.items():
                lam[k].append(int(m[s]) if m[s] >= 0 else 99)
            for k, c in (("axis", int(turns[i][s])), ("all", int(switches[i][s]))):
                want = c + 1 if 0 <= c < 12 else -1          # -1 in the cache: no 4-connected route
                mism[k] += int(maps[f"{k}_r0"][s] != want)
    out = dict(r=args.r, queries=len(lam["axis_r0"]), check_vs_bfs_mismatches=mism, reach={}, median={})
    for k, v in lam.items():
        v = np.array(v)
        out["reach"][k] = {L: float((v <= L).mean()) for L in (1, 2, 4, 8)}
        out["median"][k] = float(np.median(v))
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
