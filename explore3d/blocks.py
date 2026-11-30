"""Channel normalization and residual blocks used by the experiment networks."""
import torch
import torch.nn as nn

from ssm_utils import rms_normalize


class Norm2d(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, C, 1, 1))

    def forward(self, x):
        return rms_normalize(x, 1) * self.w


class Norm3d(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1, C, 1, 1, 1))

    def forward(self, x):
        return rms_normalize(x, 1) * self.w


class Block2d(nn.Module):
    def __init__(self, C, mixer):
        super().__init__()
        self.n1, self.mix, self.n2 = Norm2d(C), mixer, Norm2d(C)
        self.ffn = nn.Sequential(nn.Conv2d(C, 2 * C, 1), nn.GELU(), nn.Conv2d(2 * C, C, 1))

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.ffn(self.n2(x))


class Block3d(nn.Module):
    def __init__(self, C, mixer):
        super().__init__()
        self.n1, self.mix, self.n2 = Norm3d(C), mixer, Norm3d(C)
        self.ffn = nn.Sequential(nn.Conv3d(C, 2 * C, 1), nn.GELU(), nn.Conv3d(2 * C, C, 1))

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.ffn(self.n2(x))
