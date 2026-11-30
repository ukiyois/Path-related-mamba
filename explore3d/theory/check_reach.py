"""Diagnose the mismatches between reach_conv.link_map (r = 0) and the cached 0-1 BFS of citymap.py.

Classifies every test query as: unreachable by 4-connected routes (cache -1), beyond the closure depth (cache + 1 > 12),
or a true disagreement. Also reports how many 4-unreachable starts become reachable with the 3x3 convolution.
  python explore3d/theory/check_reach.py --data /data/datasets/citymap/mixed_064_moore_c16.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from citymap import load  # noqa: E402
from reach_conv import link_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/datasets/citymap/mixed_064_moore_c16.npz")
    ap.add_argument("--max_l", type=int, default=12)
    args = ap.parse_args()
    free, goal, _ = load(args.data)[2]
    ev = np.load(Path(args.data).with_name("citymap_eval_v1.npz"))
    starts, turns, switches = ev["starts2"], ev["turns2"], ev["switches2"]
    out = {f: dict(unreachable=0, beyond=0, true=0, examples=[]) for f in ("axis", "all")}
    conv_rescued = dict(unreachable4=0, reached_all_r1=0, lam_all_r1=[])
    for i in range(len(free)):
        fr = free[i] > 0
        g = tuple(int(v) for v in np.argwhere(goal[i] > 0)[0])
        m = {"axis": link_map(fr, g, "axis", 0, args.max_l), "all": link_map(fr, g, "all", 0, args.max_l)}
        a1 = link_map(fr, g, "all", 1, args.max_l)
        cache = {"axis": turns[i], "all": switches[i]}
        for s in map(tuple, starts[i].tolist()):
            for f in ("axis", "all"):
                c, lam = int(cache[f][s]), int(m[f][s])
                if c < 0:
                    if lam >= 0:
                        out[f]["true"] += 1
                        out[f]["examples"].append([i, list(s), c, lam])
                    else:
                        out[f]["unreachable"] += 1
                elif c + 1 != lam:
                    if lam < 0 and c + 1 > args.max_l:
                        out[f]["beyond"] += 1
                    else:
                        out[f]["true"] += 1
                        out[f]["examples"].append([i, list(s), c, lam])
            if int(switches[i][s]) < 0:
                conv_rescued["unreachable4"] += 1
                if a1[s] >= 0:
                    conv_rescued["reached_all_r1"] += 1
                    conv_rescued["lam_all_r1"].append(int(a1[s]))
    for f in out:
        out[f]["examples"] = out[f]["examples"][:10]
    lam = np.array(conv_rescued.pop("lam_all_r1") or [0])
    conv_rescued["lam_all_r1_hist"] = {int(k): int((lam == k).sum()) for k in np.unique(lam)}
    res = dict(queries=int(starts.shape[0] * starts.shape[1]), mismatch=out, conv=conv_rescued)
    print(json.dumps(res, indent=1))
    with open("runs_theory/check_reach.json", "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()
