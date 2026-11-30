"""Three-dimensional experiment mixers and their shared construction."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from scan_orders import make_orders


class RoesserMixer(nn.Module):
    def __init__(self, C, coupling=True, legacy=False):
        super().__init__()
        from irrot3d_v3 import Roesser3DMixer
        self.m = Roesser3DMixer(
            C, n_heads=2, d_state=16,
            coverage_mode="factorized" if coupling or legacy else "forward",
            use_gabor=legacy, local_dw_kernel=None if legacy else 3,
            axis_only=not coupling and not legacy)
        if not coupling and legacy:
            self.m.coupling_lambda = 0.0

    def forward(self, x):
        return self.m(x)


def _head_orthant_mixer(C, n_heads=4, d_state=8, legacy=False):
    from irrot3d_v3 import Roesser3DMixer
    flips = ((), (1,), (2,), (1, 2))
    return Roesser3DMixer(
        C, n_heads=n_heads, d_state=d_state, coverage_mode="factorized",
        use_gabor=legacy, local_dw_kernel=None if legacy else 3,
        head_flips=[flips[k % 4] for k in range(n_heads)],
        solver_backend=os.environ.get("WF3_MODE", "front"))


class RoesserOrthants(nn.Module):
    def __init__(self, C, flips, legacy=False):
        super().__init__()
        self.flips = flips
        self.m = nn.ModuleList(RoesserMixer(C, legacy=legacy).m for _ in flips)

    def forward(self, x):
        outputs = [m(x.flip(axes)).flip(axes) if axes else m(x)
                   for axes, m in zip(self.flips, self.m)]
        return sum(outputs) / len(outputs)


class MambaMixer(nn.Module):
    """Bidirectional Mamba over one or more scan orders of the volume. ``orders`` is either a list of
    fixed permutations (one input size) or an order name ("raster", "tri", "hilbert"), in which case the
    permutations are built for each input size on first use and cached."""

    def __init__(self, C, orders, d_state=16):
        super().__init__()
        from mamba_ssm import Mamba
        self.dw = nn.Conv3d(C, C, 3, padding=1, groups=C)
        if isinstance(orders, str):
            self.kind, k = orders, (3 if orders == "tri" else 1)
            self._cache = {}
        else:
            self.kind, k = None, len(orders)
            for i, o in enumerate(orders):
                self.register_buffer(f"perm{i}", o, persistent=False)
        self.k = k
        self.f = nn.ModuleList(Mamba(d_model=C, d_state=d_state, d_conv=4, expand=2) for _ in range(k))
        self.b = nn.ModuleList(Mamba(d_model=C, d_state=d_state, d_conv=4, expand=2) for _ in range(k))
        self._order_cache = {}

    def _perms(self, D, H, W, device):
        if self.kind is None:
            return [getattr(self, f"perm{i}") for i in range(self.k)]
        key = (D, H, W, str(device))
        if key not in self._cache:
            self._cache[key] = [o.to(device) for o in make_orders(self.kind, D, H, W)]
        return self._cache[key]

    def forward(self, x):
        B, C, D, H, W = x.shape
        flat = self.dw(x).reshape(B, C, -1)
        out = torch.zeros_like(flat)
        key = (D, H, W, x.device)
        if key not in self._order_cache:
            pairs = []
            for perm in self._perms(D, H, W, x.device):
                order = perm.detach().cpu()
                expected = torch.arange(D * H * W)
                if order.ndim != 1:
                    raise ValueError("Scan order must be a full volume permutation")
                values, inverse = order.sort()
                if not torch.equal(values, expected):
                    raise ValueError("Scan order must be a full volume permutation")
                pairs.append((perm, inverse.to(x.device)))
            self._order_cache[key] = pairs
        for i, (perm, inverse) in enumerate(self._order_cache[key]):
            seq = _UniqueReorder.apply(flat, perm, inverse).transpose(1, 2).contiguous()
            y = self.f[i](seq) + self.b[i](seq.flip(1)).flip(1)
            out = out + _UniqueReorder.apply(y.transpose(1, 2), inverse, perm)
        return (out / self.k).reshape(B, C, D, H, W)


class _UniqueReorder(torch.autograd.Function):
    """For a bijection the transpose is its inverse, with no scatter-add."""

    @staticmethod
    def forward(ctx, source, order, inverse):
        ctx.save_for_backward(order, inverse)
        return source.index_select(-1, order)

    @staticmethod
    def backward(ctx, grad):
        order, inverse = ctx.saved_tensors
        return _UniqueReorder.apply(grad, inverse, order), None, None


class ConvMixer(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.dw = nn.Conv3d(C, C, 3, padding=1, groups=C)
        self.pw = nn.Conv3d(C, C, 1)

    def forward(self, x):
        return self.pw(F.gelu(self.dw(x)))


def make_mixer(kind, C, legacy=False):
    if kind in ("routed", "iso"):
        from routed3d import RoutedRoesser3D
        return RoutedRoesser3D(C, routing="learned" if kind == "routed" else "uniform")
    if kind == "iso_ab":
        return _head_orthant_mixer(C, d_state=14, legacy=legacy)
    if kind in ("b0", "roesser_b0", "roesser"):
        return RoesserMixer(C, coupling=kind == "roesser", legacy=legacy)
    if kind == "roesser_oh":
        return _head_orthant_mixer(C, legacy=legacy)
    if kind in ("roesser_o2", "roesser_o4"):
        flips = ((), (2,)) if kind == "roesser_o2" else ((), (2,), (3,), (2, 3))
        return RoesserOrthants(C, flips, legacy=legacy)
    if kind.startswith("mamba_"):
        return MambaMixer(C, kind[6:])
    if kind == "conv":
        return ConvMixer(C)
    raise ValueError(f"unknown 3-D mixer {kind!r}")
