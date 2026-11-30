"""Capacity across a cut: rank of the block of the kernel that maps inputs above a horizontal cut to outputs below it.

(a) A raster serialization: one scan over the row-major order with an N-dimensional diagonal state,
    h_t = a_t * h_{t-1} + b_t u_t,  y_t = <c_t, h_t>.
    Every output below the cut sees the inputs above it only through h at the last site above the cut: rank <= N.
(b) A two-dimensional coupled sweep (eq. 2 of the paper, orthant (+,+)) with an N-dimensional state per axis and an
    output y = <c, h_1 + h_2>: the cut is crossed by the vertical states of all n columns: rank <= n N.
Gates are drawn uniformly from [0.3, 0.9] (input-independent here: the support and rank do not depend on how gates are
computed). Exact float64 kernels; ranks with a relative tolerance of 1e-9 of the largest singular value.
  python explore3d/theory/cut_capacity.py
"""
import json
import os

import numpy as np

rng = np.random.default_rng(0)


def raster_kernel(n, N):
    T = n * n
    a = rng.uniform(0.3, 0.9, (T, N))
    b = rng.uniform(0.3, 0.9, (T, N))
    c = rng.uniform(0.3, 0.9, (T, N))
    K = np.zeros((T, T))
    for s in range(T):                                   # response to a unit input at s
        h = b[s].copy()
        K[s, s] = c[s] @ h
        for t in range(s + 1, T):
            h = a[t] * h
            K[t, s] = c[t] @ h
    return K


def sweep_kernel(n, N):
    T = n * n
    a = rng.uniform(0.3, 0.9, (n, n, N))
    bc = rng.uniform(0.3, 0.9, (n, n, N))
    B = rng.uniform(0.3, 0.9, (n, n, N))
    c = rng.uniform(0.3, 0.9, (n, n, N))
    K = np.zeros((T, T))
    for s in range(T):
        sy, sx = divmod(s, n)
        h1 = np.zeros((n, n, N))                          # state arriving at (y, x) from above (axis 1)
        h2 = np.zeros((n, n, N))                          # state arriving at (y, x) from the left (axis 2)
        for y in range(sy, n):
            for x in range(n):
                if y == sy and x < sx:
                    continue
                u = B[y, x] if (y, x) == (sy, sx) else 0.0
                if y + 1 < n:
                    h1[y + 1, x] = a[y, x] * h1[y, x] + bc[y, x] * h2[y, x] + u
                if x + 1 < n:
                    h2[y, x + 1] = a[y, x] * h2[y, x] + bc[y, x] * h1[y, x] + u
        y_out = (c * (h1 + h2)).sum(-1).ravel()
        y_out[s] += 1.0                                   # skip term: the site reads its own input
        K[:, s] = y_out
    return K


def cut_rank(K, n):
    top = np.arange(0, (n // 2) * n)
    bot = np.arange((n // 2) * n, n * n)
    M = K[np.ix_(bot, top)]
    s = np.linalg.svd(M, compute_uv=False)
    return int((s > 1e-9 * s[0]).sum()) if s[0] > 0 else 0


def main():
    rows = []
    for n in (8, 12, 16):
        for N in (1, 2, 4):
            r = dict(n=n, N=N, raster=cut_rank(raster_kernel(n, N), n), sweep=cut_rank(sweep_kernel(n, N), n),
                     bound_raster=N, bound_sweep=min(n * N, (n // 2) * n))
            rows.append(r)
            print(json.dumps(r), flush=True)
    os.makedirs("runs_theory", exist_ok=True)
    with open("runs_theory/cut_capacity.json", "w") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()
