"""Numerical and optimizer conventions shared by experiment and scan modules."""
import torch
import torch.nn as nn


def rms_normalize(x, dim, eps=1e-5):
    """Square and reduce in the accumulator dtype, preserving float64 checks."""
    acc = x if x.dtype in (torch.float32, torch.float64) else x.float()
    scale = torch.rsqrt(acc.square().mean(dim, keepdim=True) + eps)
    return x * scale.to(x.dtype)


def decay_groups(model, weight_decay):
    """Decay learned linear/convolution kernels, honoring explicit exclusions."""
    kernels = {id(module.weight) for module in model.modules()
               if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))}
    decay, no_decay = [], []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        target = (decay if id(parameter) in kernels
                  and not getattr(parameter, "_no_weight_decay", False) else no_decay)
        target.append(parameter)
    return [{"params": decay, "weight_decay": weight_decay, "tag": "decay"},
            {"params": no_decay, "weight_decay": 0.0, "tag": "nodecay"}]
