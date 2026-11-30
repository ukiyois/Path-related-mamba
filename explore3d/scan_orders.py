"""Bijective spatial orders shared by serialized scan baselines."""
import math

import numpy as np
import torch


def hilbert_index_3d(coords: np.ndarray, bits: int) -> np.ndarray:
    """Skilling's transform: coords (N,3) ints in [0, 2**bits) -> Hilbert index (N,)."""
    X = coords.astype(np.int64).T.copy()            # (3, N)
    n = X.shape[0]
    M = 1 << (bits - 1)
    Q = M
    while Q > 1:
        P = Q - 1
        for i in range(n):
            hit = (X[i] & Q) != 0
            X[0] = np.where(hit, X[0] ^ P, X[0])
            t = np.where(hit, 0, (X[0] ^ X[i]) & P)
            X[0] ^= t
            X[i] ^= t
        Q >>= 1
    for i in range(1, n):
        X[i] ^= X[i - 1]
    t = np.zeros_like(X[0])
    Q = M
    while Q > 1:
        t = np.where((X[n - 1] & Q) != 0, t ^ (Q - 1), t)
        Q >>= 1
    for i in range(n):
        X[i] ^= t
    h = np.zeros_like(X[0])
    for b in range(bits - 1, -1, -1):
        for i in range(n):
            h = (h << 1) | ((X[i] >> b) & 1)
    return h


def make_orders(kind, D, H, W):
    """List of permutations (index into the d-major flat volume) for the Mamba scans."""
    flat = torch.arange(D * H * W).view(D, H, W)
    if kind == "raster":
        return [flat.permute(1, 2, 0).reshape(-1)]                  # y slowest, d fastest
    if kind == "tri":
        return [flat.permute(1, 2, 0).reshape(-1),                  # d fastest
                flat.permute(0, 1, 2).reshape(-1),                  # x fastest
                flat.permute(2, 0, 1).reshape(-1)]                  # y fastest
    if kind == "hilbert":
        bits = max(1, math.ceil(math.log2(max(D, H, W))))
        dz, yz, xz = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
        coords = np.stack([dz.ravel(), yz.ravel(), xz.ravel()], 1)
        order = np.argsort(hilbert_index_3d(coords, bits), kind="stable")
        return [torch.from_numpy(order)]
    raise ValueError(kind)
