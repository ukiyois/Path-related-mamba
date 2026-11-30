"""Link distance of shifted-window attention (Swin): exact reach by iterating window unions, against the closed form.

A layer with window size w joins every pair of sites in one window; layers alternate the plain partition (blocks
[jw, (j+1)w)) and the partition shifted by w/2 (as timm's cyclic shift with masks). After L layers the sites that
depend on p form a box; the closed form for the link distance is
    lambda_W(p, q) = 1 + ceil( d(q, B_p) / (w/2) ),
with B_p the plain window of p and d the Chebyshev distance from q to that box (0 inside it).
Writes the agreement over all pairs (p from a grid of sources, every q) as JSON.
  python explore3d/theory/window_reach.py --n 64 --w 8
"""
import argparse
import json

import numpy as np


def window_ids(n, w, offset):
    idx = (np.arange(n) + offset) // w                     # offset w/2: blocks start at -w/2
    return idx[:, None] * (n + 2) + idx[None, :]


def exact_lambda(n, w, p, max_layers=64):
    """Layer at which each site first depends on p (layer 1 = plain partition)."""
    lam = np.full((n, n), -1, np.int32)
    reach = np.zeros((n, n), bool)
    reach[p] = True
    lam[p] = 0
    for layer in range(1, max_layers + 1):
        ids = window_ids(n, w, 0 if layer % 2 == 1 else w // 2)
        hit = np.unique(ids[reach])
        reach = np.isin(ids, hit)
        lam[(lam < 0) & reach] = layer
        if reach.all():
            break
    return lam


def closed_form(n, w, p):
    y0, x0 = (p[0] // w) * w, (p[1] // w) * w               # plain window of p
    yy, xx = np.mgrid[0:n, 0:n]
    dy = np.maximum(0, np.maximum(y0 - yy, yy - (y0 + w - 1)))
    dx = np.maximum(0, np.maximum(x0 - xx, xx - (x0 + w - 1)))
    d = np.maximum(dy, dx)
    lam = 1 + np.ceil(d / (w / 2)).astype(np.int32)
    lam[p] = 0
    return lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--out", default="runs_theory/window_reach.json")
    args = ap.parse_args()
    n, w = args.n, args.w
    sources = [(y, x) for y in range(0, n, 5) for x in range(0, n, 7)]
    agree, total, worst = 0, 0, 0
    for p in sources:
        a, b = exact_lambda(n, w, p), closed_form(n, w, p)
        agree += int((a == b).sum())
        total += a.size
        worst = max(worst, int(np.abs(a - b).max()))
    cheb = lambda p: np.maximum(np.abs(np.mgrid[0:n, 0:n][0] - p[0]), np.abs(np.mgrid[0:n, 0:n][1] - p[1]))
    p = (n // 2, n // 2)
    lam = exact_lambda(n, w, p)
    slope = float(np.polyfit(cheb(p)[lam > 1].ravel(), lam[lam > 1].ravel(), 1)[0])
    r = dict(n=n, w=w, sources=len(sources), pairs=total, agree=agree / total, max_abs_diff=worst,
             layers_per_cell=slope, predicted_layers_per_cell=2 / w)
    print(json.dumps(r))
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(r, f)


if __name__ == "__main__":
    main()
