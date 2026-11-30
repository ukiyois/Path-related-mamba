"""Shared construction of the two-dimensional experiment mixers."""
import torch.nn as nn
import torch.nn.functional as F


class ConvMix(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.dw = nn.Conv2d(C, C, 3, padding=1, groups=C)
        self.pw = nn.Conv2d(C, C, 1)

    def forward(self, x):
        return self.pw(F.gelu(self.dw(x)))


def make_mixer(kind, C, n, layer=0, legacy=False):
    import zoo2d_ext
    if kind in zoo2d_ext.KINDS:
        return zoo2d_ext.build_mixer(kind, C, n, layer)
    if kind in ("roesser", "roesser_b0", "sum4", "roesser_o2", "roesser_d2", "roesser_g2"):
        from roesser_mixers import Roesser2D, RoesserDouble2D, RoesserGroups2D, RoesserOrthants2D
        if kind in ("roesser", "roesser_b0", "sum4"):
            return Roesser2D(C, variant="sum4" if kind == "sum4" else "roesser_fwd",
                             coupling=kind != "roesser_b0", legacy=legacy)
        cls = {"roesser_o2": RoesserOrthants2D, "roesser_d2": RoesserDouble2D,
               "roesser_g2": RoesserGroups2D}[kind]
        return cls(C, legacy=legacy)
    if kind in ("vmamba", "mamba2d", "rowcol", "vssd", "attn"):
        import zoo2d
        if kind == "attn":
            return zoo2d.Attention2D(C, n)
        cls = {"vmamba": zoo2d.VMambaSS2D, "mamba2d": zoo2d.Mamba2DMixer,
               "rowcol": zoo2d.RowColMamba, "vssd": zoo2d.NonCausalSSD}[kind]
        return cls(C)
    if kind.startswith("mamba_"):
        from corridor import Mamba2D
        return Mamba2D(C, kind[6:], n)
    if kind == "conv":
        return ConvMix(C)
    raise ValueError(f"unknown 2-D mixer {kind!r}")
