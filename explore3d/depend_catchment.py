"""Which geometry do trained catchment networks follow: the flow route, or the catchment region? (inference only)

For every catchment cell of the test outlets (two per tile), the link distance from the outlet is computed in two
carriers: along the flow route (a D8 diagonal step taken as two unit steps), and along any 4-connected path inside the
catchment region. Families: axis-aligned segments; monotone pieces of orthant pair A {(+,+), (-,-)} (the pair of the
unflipped coupled sweep: staircases falling to the right, rows down); of pair B {(+,-), (-,+)}; of all four orthants.

Orthant-blindness test: a network that carries the outlet along routes with one pair (A) must recall fewer cells whose
route is short in pair B and long in pair A than of the mirrored cells; a network with both pairs (channel groups)
must not care. The same split by region distances tells whether the region is the carrier instead.

  python explore3d/depend_catchment.py --ckpts runs/catchment/catchment_roesser_L4_C64.pt ... --out runs/catchment
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d"), str(ROOT / "explore3d" / "data")]

import numba as nb
import numpy as np
import torch

from experiment import load_checkpoint, model_state, legacy_checkpoint, load_model_state

from catchment import load, make_batch
from check_catchment import DY, DX
from corridor import build

FAMS = ("axis", "pairA", "pairB", "orthants")
BINS = [1, 3, 5, 9, 17]
QUAD = [(1, 1), (1, -1), (-1, 1), (-1, -1)]                 # (sign row, sign column)


def compat_table():
    """compat[f, k, s] for the eight D8 steps k (DY, DX) and states s (unused states False)."""
    c = np.zeros((4, 8, 4), np.bool_)
    for k in range(8):
        dy, dx = DY[k], DX[k]
        c[0, k, 0] = dy == 0
        c[0, k, 1] = dx == 0
        for s, (sy, sx) in enumerate(QUAD):
            fits = (dy == 0 or dy == sy) and (dx == 0 or dx == sx)
            c[3, k, s] = fits
            if s in (0, 3):
                c[1, k, 0 if s == 0 else 1] = fits
            else:
                c[2, k, 0 if s == 1 else 1] = fits
    return c


COMPAT = compat_table()
NSTATE = np.array([2, 2, 2, 4])


@nb.njit(cache=True)
def route_links(start, idx, p, n, compat, nstate):
    """Pieces of the flow route from every catchment cell to p (as check_catchment.route_links, any number of families)."""
    m = n * n
    big = 1 << 20
    F = compat.shape[0]
    out = np.full((F, m), -1, np.int32)
    for f in range(F):
        ns = nstate[f]
        H = np.full((m, 4), big, np.int64)
        stack = [p]
        while len(stack) > 0:
            u = stack.pop()
            uy, ux = u // n, u % n
            for j in range(start[u], start[u + 1]):
                v = idx[j]
                dy, dx = uy - v // n, ux - v % n
                k = 0
                for kk in range(8):
                    if DY[kk] == dy and DX[kk] == dx:
                        k = kk
                fit = False
                for s in range(ns):
                    if compat[f, k, s]:
                        fit = True
                if fit:
                    for s in range(ns):
                        if compat[f, k, s]:
                            if u == p:
                                H[v, s] = 1
                            else:
                                b = big
                                for s2 in range(ns):
                                    c = H[u, s2] + (1 if s2 != s else 0)
                                    if c < b:
                                        b = c
                                H[v, s] = b
                else:
                    k1 = 0 if dx == 1 else 4
                    k2 = 2 if dy == 1 else 6
                    for order in range(2):
                        a, b2 = (k1, k2) if order == 0 else (k2, k1)
                        for s1 in range(ns):
                            if not compat[f, a, s1]:
                                continue
                            for s2 in range(ns):
                                if not compat[f, b2, s2]:
                                    continue
                                inner = 1 if s1 != s2 else 0
                                if u == p:
                                    c = 1 + inner
                                else:
                                    c = big
                                    for s3 in range(ns):
                                        cc = H[u, s3] + (1 if s3 != s2 else 0) + inner
                                        if cc < c:
                                            c = cc
                                if c < H[v, s1]:
                                    H[v, s1] = c
                stack.append(v)
        for v in range(m):
            b = big
            for s in range(ns):
                if H[v, s] < b:
                    b = H[v, s]
            if b < big:
                out[f, v] = b
        out[f, p] = 0
    return out


@nb.njit(cache=True)
def region_links(member, p, n, compat, nstate):
    """Pieces of the best 4-connected path from p to every cell inside the region (0-1 search over cell x state)."""
    m = n * n
    big = 1 << 20
    F = compat.shape[0]
    out = np.full((F, m), -1, np.int32)
    units = np.array([0, 2, 4, 6])                          # E, S, W, N
    for f in range(F):
        ns = nstate[f]
        D = np.full((m, 4), big, np.int64)
        qv = np.empty(m * 64, np.int64)                     # every push lowers a distance: at most 7 per cell x state
        qs = np.empty(m * 64, np.int64)
        head, tail = m * 32, m * 32                         # deque in the middle of the buffer
        for s in range(ns):
            D[p, s] = 1
            qv[tail] = p; qs[tail] = s; tail += 1
        while head < tail:
            v, s = qv[head], qs[head]
            head += 1
            d = D[v, s]
            y, x = v // n, v % n
            for s2 in range(ns):                            # change state: one more piece
                if s2 != s and d + 1 < D[v, s2]:
                    D[v, s2] = d + 1
                    qv[tail] = v; qs[tail] = s2; tail += 1
            for kk in range(4):
                k = units[kk]
                if not compat[f, k, s]:
                    continue
                yy, xx = y + DY[k], x + DX[k]
                if 0 <= yy < n and 0 <= xx < n:
                    u = yy * n + xx
                    if member[u] and d < D[u, s]:
                        D[u, s] = d
                        head -= 1
                        qv[head] = u; qs[head] = s
        for v in range(m):
            b = big
            for s in range(ns):
                if D[v, s] < b:
                    b = D[v, s]
            if b < big and member[v]:
                out[f, v] = b
        out[f, p] = 0
    return out


def binned(vals, ok):
    b = np.searchsorted(BINS, vals, side="right") - 1
    tot = np.bincount(b[vals > 0], minlength=len(BINS))
    hit = np.bincount(b[vals > 0], weights=ok[vals > 0], minlength=len(BINS))
    return tot, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data", default="/data/datasets/catchment")
    ap.add_argument("--regions", default="eu,af,as,na,sa,au")
    ap.add_argument("--outlets", type=int, default=2)
    ap.add_argument("--out", default="runs/catchment")
    args = ap.parse_args()
    dev = "cuda"
    _, _, test = load(args.data, args.regions.split(","))
    n = test["dem"].shape[-1]
    pairs = [(t, int(p)) for t in range(len(test["outlets"])) for p in test["outlets"][t][:args.outlets] if p >= 0]
    geo = []                                                 # per outlet: (cells, route links, region links)
    for i in range(0, len(pairs), 64):
        tiles, outs = zip(*pairs[i:i + 64])
        _, y, trees = make_batch(test, np.array(tiles), np.array(outs))
        for b, p in enumerate(outs):
            mem = y[b].astype(bool).ravel()
            cells = mem.copy(); cells[p] = False
            rl = route_links(*trees[b], p, n, COMPAT, NSTATE)[:, cells]
            gl = region_links(mem, p, n, COMPAT, NSTATE)[:, cells]
            geo.append((np.flatnonzero(cells), rl, gl))
    for ck in args.ckpts:
        stem = Path(ck).stem
        model = stem.split("_L")[0].replace("catchment_", "")
        L = int(stem.split("_L")[1].split("_")[0])
        sd = load_checkpoint(ck)
        net = build(model, 64, L, n, in_ch=2, out_ch=1, legacy=legacy_checkpoint(sd))
        net[0] = torch.nn.Conv2d(2, 64, 3, padding=1)
        load_model_state(net, model_state(sd))
        net = net.to(dev).eval()
        res = {k: {f: np.zeros((2, len(BINS))) for f in FAMS} for k in ("route", "region")}
        blind = {k: np.zeros((2, 2)) for k in ("route", "region")}    # rows: A-blind, B-blind; cols: n, hits
        j = 0
        with torch.no_grad():
            for i in range(0, len(pairs), 64):
                tiles, outs = zip(*pairs[i:i + 64])
                x, _, _ = make_batch(test, np.array(tiles), np.array(outs))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = (net(torch.from_numpy(x).to(dev))[:, 0].float() > 0).cpu().numpy()
                for b in range(len(outs)):
                    idx, rl, gl = geo[j]; j += 1
                    ok = pred[b].ravel()[idx].astype(np.float64)
                    for key, links in (("route", rl), ("region", gl)):
                        for fi, f in enumerate(FAMS):
                            t, h = binned(links[fi], ok)
                            res[key][f][0] += t; res[key][f][1] += h
                        a, bb = links[1], links[2]
                        sel_a = (bb <= 4) & (a >= 9)              # short in B, long in A: blind for pair A
                        sel_b = (a <= 4) & (bb >= 9)
                        blind[key][0] += (sel_a.sum(), ok[sel_a].sum())
                        blind[key][1] += (sel_b.sum(), ok[sel_b].sum())
        rec = dict(ckpt=stem, model=model, L=L, outlets=len(pairs),
                   recall={k: {f: {f"{lo}-{hi - 1}" if hi else f"{lo}+": dict(n=int(v[0, i]), recall=float(v[1, i] / max(v[0, i], 1)))
                                   for i, (lo, hi) in enumerate(zip(BINS, BINS[1:] + [0]))} for f, v in res[k].items()}
                           for k in res},
                   blind={k: dict(pairA_blind=dict(n=int(v[0, 0]), recall=float(v[0, 1] / max(v[0, 0], 1))),
                                  pairB_blind=dict(n=int(v[1, 0]), recall=float(v[1, 1] / max(v[1, 0], 1))))
                          for k, v in blind.items()})
        print(json.dumps(rec), flush=True)
        with open(Path(args.out) / "depend_catchment.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
