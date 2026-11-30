"""Zero-training check of catchment delineation on HydroSHEDS before any training.

Task under test: the void-filled (not hydrologically conditioned) DEM of an n x n tile plus a marked outlet cell p ->
the catchment of p, i.e. every cell whose water reaches p, from the HydroSHEDS flow directions (derived from the
conditioned DEM). Printed per region:
  - how often the steepest descent on the raw DEM already gives the official direction (local evidence);
  - pit filling + D8 on the raw DEM, the classical pipeline on the same input: catchment IoU against the official one;
  - for cells near p, the share that drains elsewhere (closeness to p does not decide membership);
  - the link distance of the flow route from a catchment cell to p for the three 2-D path families: axis-aligned
    segments, monotone pieces of one orthant pair, monotone pieces of all four orthants.

  python explore3d/data/check_catchment.py --root /data/datasets/hydrosheds --region eu
"""
from __future__ import annotations

import argparse
import heapq

import numba as nb
import numpy as np
import tifffile

DY = np.array([0, 1, 1, 1, 0, -1, -1, -1])     # D8 codes 1, 2, 4, ..., 128 = E, SE, S, SW, W, NW, N, NE (y down)
DX = np.array([1, 1, 0, -1, -1, -1, 0, 1])
CODE2K = np.full(256, -1, np.int8)
for _k, _c in enumerate([1, 2, 4, 8, 16, 32, 64, 128]):
    CODE2K[_c] = _k
DIST = np.hypot(DY, DX)


def compat_table():
    """compat[f, k, s]: D8 step k fits state s of family f (0 axis: x / y; 1 one orthant pair: (+,+) / (-,-);
    2 all orthants: (+,+), (+,-), (-,+), (-,-) as (sign y, sign x)). Unused states are False."""
    c = np.zeros((3, 8, 4), np.bool_)
    quad = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for k in range(8):
        dy, dx = DY[k], DX[k]
        if dy == 0:
            c[0, k, 0] = True
        if dx == 0:
            c[0, k, 1] = True
        for s, (sy, sx) in enumerate(quad):
            fits = (dy == 0 or dy == sy) and (dx == 0 or dx == sx)
            c[2, k, s] = fits
            if s in (0, 3):
                c[1, k, 0 if s == 0 else 1] = fits
    return c


COMPAT = compat_table()
NSTATE = np.array([2, 2, 4])


@nb.njit(cache=True)
def down_of(dk):
    n = dk.shape[0]
    down = np.full(n * n, -1, np.int64)
    for y in range(n):
        for x in range(n):
            k = dk[y, x]
            if k >= 0:
                yy, xx = y + DY[k], x + DX[k]
                if 0 <= yy < n and 0 <= xx < n:
                    down[y * n + x] = yy * n + xx
    return down


@nb.njit(cache=True)
def fill_d8(z):
    """Priority-flood pit filling (with a small rise across flats) from the tile border, then steepest descent."""
    n = z.shape[0]
    f = z.copy()
    seen = np.zeros((n, n), np.bool_)
    heap = [(0.0, np.int64(0))]
    heap.pop()
    for y in range(n):
        for x in range(n):
            if y == 0 or x == 0 or y == n - 1 or x == n - 1:
                seen[y, x] = True
                heapq.heappush(heap, (f[y, x], np.int64(y * n + x)))
    while len(heap) > 0:
        zc, i = heapq.heappop(heap)
        y, x = i // n, i % n
        for k in range(8):
            yy, xx = y + DY[k], x + DX[k]
            if 0 <= yy < n and 0 <= xx < n and not seen[yy, xx]:
                seen[yy, xx] = True
                if f[yy, xx] <= zc:
                    f[yy, xx] = zc + 1e-6
                heapq.heappush(heap, (f[yy, xx], np.int64(yy * n + xx)))
    down = np.full(n * n, -1, np.int64)
    for y in range(n):
        for x in range(n):
            best = 0.0
            for k in range(8):
                yy, xx = y + DY[k], x + DX[k]
                if 0 <= yy < n and 0 <= xx < n:
                    d = (f[y, x] - f[yy, xx]) / DIST[k]
                    if d > best:
                        best = d
                        down[y * n + x] = yy * n + xx
    return down


@nb.njit(cache=True)
def kids_csr(down):
    m = down.shape[0]
    cnt = np.zeros(m + 1, np.int64)
    for v in range(m):
        if down[v] >= 0:
            cnt[down[v] + 1] += 1
    start = np.cumsum(cnt)
    fill = start[:-1].copy()
    idx = np.empty(start[-1], np.int64)
    for v in range(m):
        u = down[v]
        if u >= 0:
            idx[fill[u]] = v
            fill[u] += 1
    return start, idx


@nb.njit(cache=True)
def accumulate(down):
    """Cells upstream of every cell, itself included (Kahn order over the flow graph)."""
    m = down.shape[0]
    indeg = np.zeros(m, np.int64)
    for v in range(m):
        if down[v] >= 0:
            indeg[down[v]] += 1
    acc = np.ones(m, np.int64)
    stack = [v for v in range(m) if indeg[v] == 0]
    while len(stack) > 0:
        v = stack.pop()
        u = down[v]
        if u >= 0:
            acc[u] += acc[v]
            indeg[u] -= 1
            if indeg[u] == 0:
                stack.append(u)
    return acc


def snap(acc, p, n, r=3):
    """The cell of largest accumulation within r cells of p (snap pour point, as done before delineating)."""
    py, px = divmod(int(p), n)
    y0, y1, x0, x1 = max(py - r, 0), min(py + r + 1, n), max(px - r, 0), min(px + r + 1, n)
    win = acc.reshape(n, n)[y0:y1, x0:x1]
    j = int(np.argmax(win))
    return (y0 + j // win.shape[1]) * n + x0 + j % win.shape[1]


@nb.njit(cache=True)
def catchment(start, idx, p, m):
    member = np.zeros(m, np.bool_)
    member[p] = True
    stack = [p]
    while len(stack) > 0:
        u = stack.pop()
        for j in range(start[u], start[u + 1]):
            member[idx[j]] = True
            stack.append(idx[j])
    return member


@nb.njit(cache=True)
def route_links(start, idx, p, n, compat, nstate):
    """Link distance (number of pieces) of the flow route from every catchment cell to p, for each family.

    H[v, s]: fewest pieces of the route v -> p whose first piece has state s. A step that fits no state (a diagonal
    for axis-aligned segments, an anti-diagonal for one orthant pair) is taken as its two unit steps in either order.
    """
    m = n * n
    big = 1 << 20
    out = np.full((3, m), -1, np.int32)
    for f in range(3):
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
                any_fit = False
                for s in range(ns):
                    if compat[f, k, s]:
                        any_fit = True
                if any_fit:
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
                else:                                       # split into the two unit steps
                    k1 = 0 if dx == 1 else 4                # x part: E or W
                    k2 = 2 if dy == 1 else 6                # y part: S or N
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/datasets/hydrosheds")
    ap.add_argument("--region", default="eu")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--tiles", type=int, default=200)
    ap.add_argument("--outlets", type=int, default=6, help="outlets per tile")
    ap.add_argument("--min_area", type=int, default=400, help="smallest catchment, in cells")
    args = ap.parse_args()
    n = args.n
    dem = tifffile.imread(f"{args.root}/hyd_{args.region}_dem_15s.tif")
    dr = tifffile.imread(f"{args.root}/hyd_{args.region}_dir_15s.tif")
    rng = np.random.default_rng(0)
    agree, iou, near, links, area, flat = [], [], {8: [], 16: [], 32: []}, [], [], []
    tries = 0
    while len(agree) < args.tiles and tries < 200000:
        tries += 1
        y0, x0 = rng.integers(0, dr.shape[0] - n), rng.integers(0, dr.shape[1] - n)
        d = dr[y0:y0 + n, x0:x0 + n]
        if (d == 255).any() or (d == 0).mean() > 0.002:
            continue
        z = dem[y0:y0 + n, x0:x0 + n].astype(np.float64)
        if (z > 30000).any() or z.std() < 1:
            continue
        dk = CODE2K[d]
        # local steepest descent on the raw DEM
        zp = np.pad(z, 1, mode="edge")
        drop = np.stack([(z - zp[1 + DY[k]:1 + DY[k] + n, 1 + DX[k]:1 + DX[k] + n]) / DIST[k] for k in range(8)])
        isflat = drop.max(0) <= 0
        agree.append(float((drop.argmax(0) == dk)[~isflat].mean()))
        flat.append(float(isflat.mean()))
        down = down_of(dk)
        start, idx = kids_csr(down)
        accm = accumulate(down)                                # in-tile accumulation, to place outlets on rivers
        cand = np.flatnonzero(accm >= args.min_area)
        if len(cand) == 0:
            continue
        w = 1.0 / accm[cand]                                   # log-uniform over catchment size
        ps = rng.choice(cand, size=min(args.outlets, len(cand)), replace=False, p=w / w.sum())
        cdown = fill_d8(z)
        cs, ci = kids_csr(cdown)
        cacc = accumulate(cdown)
        yy, xx = np.divmod(np.arange(n * n), n)
        for p in ps:
            mem = catchment(start, idx, p, n * n)
            cm = catchment(cs, ci, snap(cacc, p, n), n * n)
            iou.append(float((mem & cm).sum() / (mem | cm).sum()))
            area.append(int(mem.sum()))
            py, px = divmod(int(p), n)
            r = np.maximum(np.abs(yy - py), np.abs(xx - px))
            for rad in near:
                sel = (r <= rad) & (r > 0)
                near[rad].append(float(1 - mem[sel].mean()))
            lk = route_links(start, idx, p, n, COMPAT, NSTATE)
            links.append(lk[:, mem & (np.arange(n * n) != p)])
    links = np.concatenate(links, axis=1)
    print(f"{args.region}: {len(agree)} tiles of {n}^2, {len(iou)} outlets, catchment median {np.median(area):.0f} cells "
          f"(p90 {np.percentile(area, 90):.0f})")
    print(f"  steepest descent on the raw DEM = official direction on {100 * np.mean(agree):.1f}% of non-flat cells; "
          f"flat cells {100 * np.mean(flat):.1f}%")
    print(f"  pit filling + D8 on the raw DEM, outlet snapped within 3 cells: catchment IoU mean {np.mean(iou):.3f}, median {np.median(iou):.3f}, "
          f"share of outlets below 0.8: {np.mean(np.array(iou) < 0.8):.2f}")
    for rad, v in near.items():
        print(f"  cells within {rad} of the outlet that drain elsewhere: {100 * np.mean(v):.1f}%")
    for f, name in enumerate(["axis-aligned", "one orthant pair", "all orthants"]):
        v = links[f]
        q = np.percentile(v, [50, 90, 99])
        print(f"  route link distance, {name}: median {q[0]:.0f}, p90 {q[1]:.0f}, p99 {q[2]:.0f}, max {v.max()}; "
              f"share > 4: {100 * (v > 4).mean():.1f}%")


if __name__ == "__main__":
    main()
