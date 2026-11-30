"""Downstream flow tracing from a raw DEM: where does water released at a cell go? A real task whose carrier is the route.

Data: the HydroSHEDS tiles of explore3d/data/prep_catchment.py (15 arc-second void-filled DEM, 128 x 128 cells,
six continents, split by blocks of tiles). Input: the DEM standardised per tile and a source cell; target: the cells
of the D8 route from the source to where it leaves the tile, under the HydroSHEDS flow directions (from the
hydrologically conditioned DEM; on the raw DEM steepest descent gives the official direction on about 62 % of the
cells, so the trace has to be learned, not copied). Tracing where a release or a spill goes is a standard operation of
hydrological analysis.

Whether a cell lies on the trace is decided by the source and by every step of the route between them, and the route
is one cell wide: nothing off the route carries the decision (a neighbouring valley looks alike and drains elsewhere).
This is unlike the catchment of an outlet, a region that a network can fill between visible divides
(explore3d/depend_catchment.py: recall there follows the link distance inside the region, not along the route). The
route from the source to a cell has a link distance in each path family, by which the results are read: axis-aligned
segments; monotone pieces of orthant pair A {(+,+), (-,-)} (the unflipped coupled sweep); of pair B {(+,-), (-,+)};
of all four orthants (a D8 diagonal step that fits no state of a family is taken as its two unit steps).

Network and training as in explore3d/catchment.py: the corridor stack with a 3 x 3 stem, BCE + soft Dice, the dihedral
group, 10k steps. Sources: cells whose in-tile route has at least MIN_LEN cells, drawn uniformly (fixed per test tile).
Metrics on the test tiles (four sources each): IoU of the trace; share of the route traced from the source before the
first missed cell; recall of route cells by link distance from the source for each family; recall on cells that are
short in one orthant pair and long in the other (orthant blindness).

  python explore3d/flowtrace.py --model roesser_g2 --L 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d"), str(ROOT / "explore3d" / "data")]

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F

from catchment import dihedral, load
from check_catchment import DX, DY, down_of
from corridor import build
from depend_catchment import COMPAT, FAMS, NSTATE

MIN_LEN = 32
BINS = [1, 3, 5, 9, 17, 33]
BIN_NAMES = [f"{lo}-{hi - 1}" for lo, hi in zip(BINS, BINS[1:])] + [f"{BINS[-1]}+"]


@nb.njit(cache=True)
def route_lengths(down):
    """Cells on the route from every cell to where it leaves the tile (itself included)."""
    m = down.shape[0]
    length = np.zeros(m, np.int64)
    stack = np.empty(m, np.int64)
    for v0 in range(m):
        if length[v0]:
            continue
        top, v = 0, v0
        while v >= 0 and length[v] == 0:
            stack[top] = v
            top += 1
            v = down[v]
        base = length[v] if v >= 0 else 0
        while top > 0:
            top -= 1
            base += 1
            length[stack[top]] = base
    return length


@nb.njit(cache=True)
def trace(down, s):
    out = [s]
    v = down[s]
    while v >= 0:
        out.append(v)
        v = down[v]
    return np.array(out)


@nb.njit(cache=True)
def path_links(path, n, compat, nstate):
    """Pieces of the route from path[0] to every path[i] for each family (forward pass, D8 diagonals split)."""
    F = compat.shape[0]
    big = 1 << 20
    out = np.zeros((F, len(path)), np.int32)
    for f in range(F):
        ns = nstate[f]
        H = np.full(4, big, np.int64)                       # fewest pieces so far, ending in state s
        for i in range(1, len(path)):
            dy = path[i] // n - path[i - 1] // n
            dx = path[i] % n - path[i - 1] % n
            k = 0
            for kk in range(8):
                if DY[kk] == dy and DX[kk] == dx:
                    k = kk
            G = np.full(4, big, np.int64)
            fit = False
            for s in range(ns):
                if compat[f, k, s]:
                    fit = True
            first = i == 1
            if fit:
                for s in range(ns):
                    if compat[f, k, s]:
                        if first:
                            G[s] = 1
                        else:
                            for s0 in range(ns):
                                c = H[s0] + (1 if s0 != s else 0)
                                if c < G[s]:
                                    G[s] = c
            else:
                k1 = 0 if dx == 1 else 4
                k2 = 2 if dy == 1 else 6
                for order in range(2):
                    a, b = (k1, k2) if order == 0 else (k2, k1)
                    for s1 in range(ns):
                        if not compat[f, a, s1]:
                            continue
                        for s2 in range(ns):
                            if not compat[f, b, s2]:
                                continue
                            inner = 1 if s1 != s2 else 0
                            if first:
                                c = 1 + inner
                            else:
                                c = big
                                for s0 in range(ns):
                                    cc = H[s0] + (1 if s0 != s1 else 0) + inner
                                    if cc < c:
                                        c = cc
                            if c < G[s2]:
                                G[s2] = c
            H = G
            b = big
            for s in range(ns):
                if H[s] < b:
                    b = H[s]
            out[f, i] = b
    return out


def sources(split, rng, per_tile):
    """Fixed evaluation sources: up to per_tile cells per tile with a route of at least MIN_LEN cells."""
    out = []
    for t in range(len(split["dirk"])):
        length = route_lengths(down_of(split["dirk"][t]))
        cand = np.flatnonzero(length >= MIN_LEN)
        for s in rng.choice(cand, size=min(per_tile, len(cand)), replace=False) if len(cand) else []:
            out.append((t, int(s)))
    return out


def make_batch(split, tiles, srcs):
    dem = split["dem"][tiles].astype(np.float32)
    mu = dem.mean((1, 2), keepdims=True)
    sd = np.maximum(dem.std((1, 2), keepdims=True), 1.0)
    B, n = len(tiles), dem.shape[-1]
    x = np.zeros((B, 2, n, n), np.float32)
    x[:, 0] = (dem - mu) / sd
    y = np.zeros((B, n, n), np.float32)
    paths = []
    for b, (t, s) in enumerate(zip(tiles, srcs)):
        x[b, 1].flat[s] = 1.0
        path = trace(down_of(split["dirk"][t]), s)
        y[b].flat[path] = 1.0
        paths.append(path)
    return x, y, paths


def draw_sources(split, tiles, rng):
    out = []
    for t in tiles:
        length = route_lengths(down_of(split["dirk"][t]))
        cand = np.flatnonzero(length >= MIN_LEN)
        out.append(int(cand[rng.integers(len(cand))]) if len(cand) else int(rng.integers(length.size)))
    return out


def evaluate(net, split, pairs, dev, batch=32):
    n = split["dem"].shape[-1]
    ious, traced = [], []
    tot = np.zeros((len(FAMS), len(BINS)))
    hit = np.zeros_like(tot)
    blind = np.zeros((2, 2))                                 # rows: pair-A blind, pair-B blind; cols: n, hits
    with torch.no_grad():
        for i in range(0, len(pairs), batch):
            tiles, srcs = zip(*pairs[i:i + batch])
            x, y, paths = make_batch(split, np.array(tiles), np.array(srcs))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = (net(torch.from_numpy(x).to(dev))[:, 0].float() > 0).cpu().numpy()
            for b, path in enumerate(paths):
                pr, lab = pred[b].ravel(), y[b].astype(bool).ravel()
                ious.append(float((pr & lab).sum() / max((pr | lab).sum(), 1)))
                ok = pr[path[1:]].astype(np.float64)
                miss = np.flatnonzero(ok == 0)
                traced.append((miss[0] if len(miss) else len(ok)) / max(len(ok), 1))
                links = path_links(path, n, COMPAT, NSTATE)[:, 1:]
                for f in range(len(FAMS)):
                    bi = np.searchsorted(BINS, links[f], side="right") - 1
                    tot[f] += np.bincount(bi, minlength=len(BINS))
                    hit[f] += np.bincount(bi, weights=ok, minlength=len(BINS))
                a, bb = links[1], links[2]
                for r, sel in enumerate(((bb <= 4) & (a >= 9), (a <= 4) & (bb >= 9))):
                    blind[r] += (sel.sum(), ok[sel].sum())
    return dict(sources=len(pairs), iou=float(np.mean(ious)), traced=float(np.mean(traced)),
                by_link={f: {BIN_NAMES[j]: dict(n=int(tot[i, j]), recall=float(hit[i, j] / tot[i, j]))
                             for j in range(len(BINS)) if tot[i, j]} for i, f in enumerate(FAMS)},
                blind=dict(pairA_blind=dict(n=int(blind[0, 0]), recall=float(blind[0, 1] / max(blind[0, 0], 1))),
                           pairB_blind=dict(n=int(blind[1, 0]), recall=float(blind[1, 1] / max(blind[1, 0], 1)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--C", type=int, default=64)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="/data/datasets/catchment")
    ap.add_argument("--regions", default="eu,af,as,na,sa,au")
    ap.add_argument("--out", default="runs/flowtrace")
    args = ap.parse_args()
    dev = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"flowtrace_{args.model}_L{args.L}_C{args.C}" + (f"_seed{args.seed}" if args.seed else "")
    train, val, test = load(args.data, args.regions.split(","))
    n = train["dem"].shape[-1]
    torch.manual_seed(args.seed)
    net = build(args.model, args.C, args.L, n, in_ch=2, out_ch=1)
    net[0] = torch.nn.Conv2d(2, args.C, 3, padding=1)
    net = net.to(dev)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    rng = np.random.default_rng(args.seed)
    ck_path = out / f"{name}.pt"
    log = open(out / f"{name}.log", "a")
    print(f"{name}: {nparam / 1e3:.1f}k params, {len(train['dem'])} / {len(val['dem'])} / {len(test['dem'])} tiles, "
          f"{args.steps} steps", file=log, flush=True)
    it0 = 0
    if ck_path.exists():                                              # resume after a crash
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        it0, rng = ck["it"], ck["rng"]
        print(f"resumed at it {it0}", file=log, flush=True)
    t0, skipped = time.time(), 0
    for it in range(it0 + 1, args.steps + 1):
        tiles = rng.integers(0, len(train["dem"]), args.batch)
        x, y, _ = make_batch(train, tiles, draw_sources(train, tiles, rng))
        ks = rng.integers(0, 8, args.batch)
        x = torch.stack([dihedral(torch.from_numpy(a), k) for a, k in zip(x, ks)]).to(dev)
        y = torch.stack([dihedral(torch.from_numpy(a), k) for a, k in zip(y, ks)]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = net(x)[:, 0].float()
        p = torch.sigmoid(logit)
        dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y) + dice.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        sched.step()
        if it % 500 == 0:
            print(f"it {it} loss {loss.item():.4f} {time.time() - t0:.0f}s", file=log, flush=True)
        if it % 1000 == 0 or it == args.steps:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, rng=rng),
                       ck_path)
    net.eval()
    v = evaluate(net, val, sources(val, np.random.default_rng(1), 2), dev)
    t = evaluate(net, test, sources(test, np.random.default_rng(2), 4), dev)
    r = dict(name=name, model=args.model, L=args.L, C=args.C, params_k=nparam / 1e3, steps=args.steps,
             seconds=time.time() - t0, skipped_steps=skipped, seed=args.seed, val=v, test=t)
    print(json.dumps(r), file=log, flush=True)
    with open(out / f"{name}.jsonl", "a") as fh:
        fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
