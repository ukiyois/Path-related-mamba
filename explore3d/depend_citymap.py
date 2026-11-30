"""How strongly the trained city-map networks' output at a query cell q depends on the input at every other cell p, by
the geometry of the street route between them (the variable of the depth bounds), and how much of that dependence
goes through walls.

For each test map and each of its evaluation start cells q: s(p) = |d y(q) / d free(p)| + |d y(q) / d goal(p)|, the
input gradient of the predicted distance at q (fp32, eval mode). Street cells p are binned by the axis turns and the
orthant switches of the best 4-connected street route from q to p (citymap.route_geometry, the same geometry as the
evaluation); walls form their own bin. Reported per model: the mean of s in each bin relative to the bin of cells on
a straight street segment through q (0 turns), the fraction of cells in each bin with s > 1e-6 of the largest s of
the query, and the share of the total sensitivity that lies on walls.

  python explore3d/depend_citymap.py --runs runs/citymap --maps 100 --out runs/depend/citymap.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d")]

import numpy as np
import torch

from experiment import load_checkpoint, model_state, legacy_checkpoint, load_model_state

from citymap import geometry_cache, load, route_geometry
from corridor import build

TURN_BINS = 7                 # 0 .. 5, 6+
SWITCH_BINS = 4               # 0 .. 2, 3+


def profile(net, free, goal, starts, dev):
    """Per-query sensitivity map s (k, H, W) for the start cells of one map."""
    k = len(starts)
    x = torch.from_numpy(np.stack([free, goal])[None].repeat(k, 0)).to(dev).requires_grad_()
    y = net(x)[:, 0]
    idx = torch.arange(k, device=dev)
    q = torch.as_tensor(starts, device=dev).long()
    gradient, = torch.autograd.grad(y[idx, q[:, 0], q[:, 1]].sum(), x)
    return gradient.abs().sum(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/citymap")
    ap.add_argument("--pattern", default=r"citymap_(roesser_b0|roesser_o2|roesser|v2dmamba)_L\d+_C\d+(_seed\d+)?\.pt$")
    ap.add_argument("--maps", type=int, default=100)
    ap.add_argument("--data", default="/data/datasets/citymap/mixed_064_moore_c16.npz")
    ap.add_argument("--out", default="runs/depend/citymap.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    splits = load(args.data)
    free, goal, _ = splits[2]
    starts = geometry_cache(args.data, splits)[2][0]
    geo = []                                                     # route geometry from every start, computed once
    for i in range(args.maps):
        geo.append([route_geometry(free[i] > 0, tuple(int(v) for v in s)) for s in starts[i]])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ck in sorted(Path(args.runs).glob("*.pt")):
        if not re.search(args.pattern, ck.name):
            continue
        m = re.match(r"citymap_(.+)_L(\d+)_C(\d+)(?:_seed(\d+))?\.pt$", ck.name)
        kind, L, C, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0)
        state = load_checkpoint(ck)
        net = build(kind, C, L, 64, legacy=legacy_checkpoint(state)).to(dev)
        load_model_state(net, model_state(state))
        net.eval()
        st_t, n_t, hit_t = np.zeros(TURN_BINS), np.zeros(TURN_BINS), np.zeros(TURN_BINS)
        st_o, n_o, hit_o = np.zeros(SWITCH_BINS), np.zeros(SWITCH_BINS), np.zeros(SWITCH_BINS)
        wall_share, n_q = 0.0, 0
        for i in range(args.maps):
            s_all = profile(net, free[i], goal[i], starts[i], dev)
            street = free[i] > 0
            for s, (turns, switches) in zip(s_all, geo[i]):
                s = s / max(s.max(), 1e-30)                     # each query normalised by its largest sensitivity
                wall_share += s[~street].sum() / max(s.sum(), 1e-30)
                n_q += 1
                for arr, st, n, hit, nb in ((turns, st_t, n_t, hit_t, TURN_BINS), (switches, st_o, n_o, hit_o, SWITCH_BINS)):
                    ok = street & (arr >= 0)
                    b = np.minimum(arr[ok], nb - 1)
                    np.add.at(st, b, s[ok])
                    np.add.at(n, b, 1)
                    np.add.at(hit, b, s[ok] > 1e-6)
        mean_t, mean_o = st_t / np.maximum(n_t, 1), st_o / np.maximum(n_o, 1)
        r = dict(name=ck.stem, kind=kind, L=L, C=C, seed=seed, maps=args.maps, queries=n_q,
                 wall_share=float(wall_share / max(n_q, 1)),
                 by_turns=dict(rel=(mean_t / max(mean_t[0], 1e-30)).tolist(), mean=mean_t.tolist(),
                               reached=(hit_t / np.maximum(n_t, 1)).tolist(), n=n_t.astype(int).tolist()),
                 by_switches=dict(rel=(mean_o / max(mean_o[0], 1e-30)).tolist(), mean=mean_o.tolist(),
                                  reached=(hit_o / np.maximum(n_o, 1)).tolist(), n=n_o.astype(int).tolist()))
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(ck.stem, "wall share %.3f" % r["wall_share"], "rel by turns", " ".join(f"{v:.2g}" for v in r["by_turns"]["rel"]),
              "| reached", " ".join(f"{v:.2f}" for v in r["by_turns"]["reached"]), flush=True)


if __name__ == "__main__":
    main()
