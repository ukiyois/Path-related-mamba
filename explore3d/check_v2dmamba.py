"""2DMamba's 2-D selective scan kernel (v2dmamba_scan, the backend of zoo2d_ext kind v2dmamba) against a direct
PyTorch implementation of the recurrence it computes: a horizontal scan h_r(i, j) = a(i, j) h_r(i, j-1) + b(i, j) x(i, j)
followed by a vertical scan h(i, j) = a(i, j) h(i-1, j) + h_r(i, j); y = <C, h> + D x. So the input at (i', j') reaches
(i, j), i' <= i and j' <= j, along one L-shaped path: along row i' to column j, then down column j. Forward and all
gradients, square and non-square grids.

  python explore3d/check_v2dmamba.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "explore3d")]

import zoo2d_ext


def reference(u, delta, A, B, C, D, delta_bias, H, W):
    b, d, L = u.shape
    k, n = B.shape[1], A.shape[1]
    dt = F.softplus(delta + delta_bias[:, None])
    a = torch.exp(dt[..., None] * A[None, :, None, :]).view(b, d, H, W, n)
    Bd = B.repeat_interleave(d // k, 1).transpose(-1, -2)                      # (b, d, L, n)
    Cd = C.repeat_interleave(d // k, 1).transpose(-1, -2).reshape(b, d, H, W, n)
    bx = (dt[..., None] * Bd * u[..., None]).view(b, d, H, W, n)
    rows, h = [], torch.zeros_like(bx[:, :, :, 0])
    for j in range(W):                                                          # horizontal scan
        h = a[:, :, :, j] * h + bx[:, :, :, j]
        rows.append(h)
    hr = torch.stack(rows, 3)
    cols, h = [], torch.zeros_like(hr[:, :, 0])
    for i in range(H):                                                          # vertical scan
        h = a[:, :, i] * h + hr[:, :, i]
        cols.append(h)
    hv = torch.stack(cols, 2)
    return (hv * Cd).sum(-1).reshape(b, d, L) + D[None, :, None] * u


def main():
    zoo2d_ext.v2dmamba(8)                                                       # imports v2dmamba_scan and csms6s
    scan = sys.modules["v2d_models.csms6s"].SelectiveScanCuda.apply
    torch.manual_seed(0)
    for (H, W), n in (((16, 16), 1), ((16, 16), 4), ((12, 20), 1), ((64, 64), 1)):
        b, k, c = 2, 4, 8
        d = k * c
        L = H * W
        mk = lambda *s, scale=1.0: (scale * torch.randn(*s, device="cuda")).requires_grad_()
        u, delta = mk(b, d, L), mk(b, d, L, scale=0.5)
        A = (-torch.rand(d, n, device="cuda") - 0.1).requires_grad_()
        B, C = mk(b, k, n, L), mk(b, k, n, L)
        D, bias = mk(d), mk(d, scale=0.5)
        args = (u, delta, A, B, C, D, bias)
        y = scan(*args, True, True, "v2dmamba", H, W)
        g_out = torch.randn_like(y)
        gk = torch.autograd.grad(y, args, g_out)
        a64 = [t.detach().double().requires_grad_() for t in args]
        y64 = reference(*a64, H, W)
        g64 = torch.autograd.grad(y64, a64, g_out.double())
        rel = lambda x, r: ((x.double() - r).norm() / r.norm()).item()
        names = ("u", "delta", "A", "B", "C", "D", "delta_bias")
        print(f"H {H} W {W} d_state {n}: forward rel err {rel(y, y64):.1e}; grads "
              + " ".join(f"{nm} {rel(g, r):.1e}" for nm, g, r in zip(names, gk, g64)))


if __name__ == "__main__":
    main()
