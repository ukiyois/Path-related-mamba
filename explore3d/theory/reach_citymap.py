"""Reach predicted by geometry alone on the city-map test set: for every family, the share of the 6000 (map, start)
queries whose start lies within L pieces of the goal, for L = 1, 2, 4, 8.

Families (link distance from the goal to the start):
  axis-aligned         1 + fewest axis turns of a 4-connected route in free space   (cached by citymap.py)
  all orthants         1 + fewest orthant switches                                   (cached by citymap.py)
  one orthant pair     1 + fewest switches between (+,+) and (-,-) monotone pieces    (computed here, 0-1 BFS)
  convolution 3x3      Chebyshev distance (radius 1 per layer; no gates, so walls do not block)
  MambaOut 7x7         ceil(Chebyshev distance / 3)
  Swin, window 8       window-hop distance with alternating shifts (window_reach.exact_lambda), walls ignored
Scans with gates open everywhere (VMamba and other serializations) reach every site in one layer.
  python explore3d/theory/reach_citymap.py --data /data/datasets/citymap/mixed_064_moore_c16.npz
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from citymap import NEWS, _zero_one_bfs, load  # noqa: E402
from window_reach import exact_lambda  # noqa: E402

UNREACHED = 99
PAIR = [(1, 1), (-1, -1)]
PAIR_MOVES = [(dy, dx, t) for dy, dx in NEWS for t, (sy, sx) in enumerate(PAIR) if dy in (0, sy) and dx in (0, sx)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/datasets/citymap/mixed_064_moore_c16.npz")
    ap.add_argument("--out", default="runs_theory/reach_citymap.json")
    args = ap.parse_args()
    free, goal, dist = load(args.data)[2]
    ev = np.load(Path(args.data).with_name("citymap_eval_v1.npz"))
    starts, turns, switches = ev["starts2"], ev["turns2"], ev["switches2"]
    lam = {k: [] for k in ("axis", "pair", "all", "conv3", "mambaout7", "swin8")}
    turn_of = []
    swin_cache = {}
    for i in range(len(free)):
        g = tuple(int(v) for v in np.argwhere(goal[i] > 0)[0])
        pair = _zero_one_bfs(free[i] > 0, g, 2, PAIR_MOVES)
        if g not in swin_cache:
            swin_cache[g] = exact_lambda(free.shape[1], 8, g)
        sw = swin_cache[g]
        for s in map(tuple, starts[i].tolist()):
            cheb = max(abs(s[0] - g[0]), abs(s[1] - g[1]))
            for k, v in (("axis", turns[i][s]), ("all", switches[i][s]), ("pair", pair[s])):
                lam[k].append(int(v) + 1 if v >= 0 else UNREACHED)   # -1: no 4-connected route
            lam["conv3"].append(cheb)
            lam["mambaout7"].append(int(np.ceil(cheb / 3)))
            lam["swin8"].append(int(sw[s]))
            turn_of.append(min(int(turns[i][s]), 6))
    lam = {k: np.array(v) for k, v in lam.items()}
    turn_of = np.array(turn_of)
    out = dict(queries=int(len(turn_of)), reach={}, by_turns={}, median={})
    for k, v in lam.items():
        out["reach"][k] = {L: float((v <= L).mean()) for L in (1, 2, 4, 8)}
        out["median"][k] = float(np.median(v))
        out["by_turns"][k] = {int(t): float((v[turn_of == t] <= 1).mean()) for t in range(7) if (turn_of == t).any()}
    out["turn_share"] = {int(t): float((turn_of == t).mean()) for t in range(7)}
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
