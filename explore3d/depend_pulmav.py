"""How strongly the trained HiPaS networks' artery / vein decision at a vessel voxel q depends on the CT input at other
voxels p of the same vessel tree, by the geometry of the route along the vessel between them (the variables of the
attenuation bound: turns of the route between axes, and its length).

Queries: vessel voxels q of the test volumes, drawn at random (fixed seed) among those whose centred 96^3 patch lies
inside the volume; artery and vein voxels alternate. s(p) = |d (z_A - z_V)(q) / d x(p)|, the input gradient of the
logit difference at q (fp32, eval mode), normalised per query by its largest value. Voxels p of the tree that contains
q (its artery or vein mask) that a 6-connected route inside that mask reaches from q within the patch are binned by
the route's length in voxels (1.6 mm) and by its axis turns (fewest changes of axis over such routes, 0-1 BFS); the
share of the total sensitivity that lies on the tree is reported too.

  python explore3d/depend_pulmav.py --ckpts runs/pulmav --out runs/depend/pulmav.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d")]

import numpy as np
import torch

from experiment import load_checkpoint, model_state, legacy_checkpoint, load_model_state

from vessel3d import VesselNet

P = 96
DIST_EDGES = (0, 4, 8, 16, 32, 64)                  # voxels along the vessel: [0,4) [4,8) [8,16) [16,32) [32,64) 64+
TURN_BINS = 7                                       # 0 .. 5, 6+
STEPS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def route_geometry(mask, q):
    """(steps, turns) from q to every voxel of mask reachable inside it; -1 elsewhere. turns: 0-1 BFS over (voxel,
    axis of the last step); steps: plain BFS."""
    shape = mask.shape
    steps = np.full(shape, -1, np.int32)
    steps[q] = 0
    dq = deque([q])
    while dq:
        v = dq.popleft()
        for d in STEPS:
            w = (v[0] + d[0], v[1] + d[1], v[2] + d[2])
            if 0 <= w[0] < shape[0] and 0 <= w[1] < shape[1] and 0 <= w[2] < shape[2] and mask[w] and steps[w] < 0:
                steps[w] = steps[v] + 1
                dq.append(w)
    inf = np.iinfo(np.int32).max
    cost = np.full((3,) + shape, inf, np.int32)
    dq = deque()
    for a in range(3):
        cost[(a,) + q] = 0
        dq.append((0, a) + q)
    while dq:
        c, a, x, y, z = dq.popleft()
        if c > cost[a, x, y, z]:
            continue
        for d in STEPS:
            b = 0 if d[0] else (1 if d[1] else 2)
            w = (x + d[0], y + d[1], z + d[2])
            if 0 <= w[0] < shape[0] and 0 <= w[1] < shape[1] and 0 <= w[2] < shape[2] and mask[w]:
                nc = c + (b != a)
                if nc < cost[(b,) + w]:
                    cost[(b,) + w] = nc
                    (dq.appendleft if nc == c else dq.append)((nc, b) + w)
    turns = cost.min(0)
    return steps, np.where(turns == inf, -1, turns)


def queries(root, names, per_volume, rng):
    out = []
    for n in names:
        z = np.load(Path(root) / f"{n}.npz")
        img, art, vein = z["img"].astype(np.float32), z["art"].astype(bool), z["vein"].astype(bool)
        if min(img.shape) < P:
            continue
        for k in range(per_volume):
            lab = art if k % 2 == 0 else vein
            c = np.argwhere(lab)
            c = c[np.all((c >= P // 2) & (c < np.array(img.shape) - P // 2), 1)]
            if not len(c):
                continue
            q = c[rng.integers(len(c))]
            sl = tuple(slice(int(v) - P // 2, int(v) - P // 2 + P) for v in q)
            tree = lab[sl]
            steps, turns = route_geometry(tree, (P // 2,) * 3)
            out.append(dict(volume=n, tree="artery" if k % 2 == 0 else "vein", x=img[sl], tree_mask=tree,
                            steps=steps, turns=turns))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--root", default="/data/datasets/hipas")
    ap.add_argument("--volumes", type=int, default=10)
    ap.add_argument("--per_volume", type=int, default=20)
    ap.add_argument("--out", default="runs/depend/pulmav.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    names = json.loads((Path(args.root) / "split.json").read_text())["test"][:args.volumes]
    Q = queries(args.root, names, args.per_volume, np.random.default_rng(0))
    print(len(Q), "queries", flush=True)
    D, T = len(DIST_EDGES), TURN_BINS
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ck in sorted(p for d in args.ckpts for p in Path(d).glob("pulmav_*.pt")):
        m = re.match(r"pulmav_(.+)_C(\d+)_L(\d+)(?:_seed(\d+))?$", ck.stem)
        kind, C, L, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0)
        state = load_checkpoint(ck)
        if state.get("it", 0) < 15000:
            print(ck.stem, "skipped: stopped at", state.get("it"), flush=True)
            continue
        net = VesselNet(kind, C, L, out=2, legacy=legacy_checkpoint(state)).to(dev)
        load_model_state(net, model_state(state))
        net.eval()
        tab_s, tab_n = np.zeros((D, T)), np.zeros((D, T))
        tree_share = 0.0
        for qd in Q:
            x = ((torch.from_numpy(qd["x"]) - 0.5) / 0.25)[None, None].to(dev).requires_grad_()
            z = net(x)
            c = P // 2
            gradient, = torch.autograd.grad(z[0, 0, c, c, c] - z[0, 1, c, c, c], x)
            s = gradient.abs()[0, 0].cpu().numpy()
            s = s / max(s.max(), 1e-30)
            tree_share += s[qd["tree_mask"]].sum() / max(s.sum(), 1e-30)
            ok = qd["steps"] >= 0
            db = np.searchsorted(DIST_EDGES, qd["steps"][ok], side="right") - 1
            tb = np.minimum(qd["turns"][ok], T - 1)
            np.add.at(tab_s, (db, tb), s[ok])
            np.add.at(tab_n, (db, tb), 1)
        mean = tab_s / np.maximum(tab_n, 1)
        by_turns = tab_s.sum(0) / np.maximum(tab_n.sum(0), 1)
        by_dist = tab_s.sum(1) / np.maximum(tab_n.sum(1), 1)
        r = dict(name=ck.stem, kind=kind, C=C, L=L, seed=seed, queries=len(Q), tree_share=float(tree_share / len(Q)),
                 dist_edges=list(DIST_EDGES), by_dist=by_dist.tolist(), by_turns=by_turns.tolist(),
                 table_mean=mean.tolist(), table_n=tab_n.astype(int).tolist())
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(ck.stem, "tree share %.3f" % r["tree_share"], "| by dist", " ".join(f"{v:.2g}" for v in by_dist),
              "| by turns", " ".join(f"{v:.2g}" for v in by_turns), flush=True)


if __name__ == "__main__":
    main()
