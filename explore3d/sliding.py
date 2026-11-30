"""Overlapping-window probability inference shared by the 2-D and 3-D tasks."""
from itertools import product

import numpy as np
import torch


def predict_windows(net, image, patch, device, channels=1, batch=1):
    """Accept a normalized channels-first image and average window probabilities."""
    if patch < 2 or batch < 1:
        raise ValueError("patch must be at least 2 and batch must be positive")
    shape = image.shape[1:]
    stride = patch // 2
    full = tuple(max(patch, -(-(size - patch) // stride) * stride + patch) for size in shape)
    padded = np.full((image.shape[0], *full), -2.0, np.float32)
    original = tuple(slice(0, size) for size in shape)
    padded[(slice(None), *original)] = image
    x = torch.from_numpy(padded)[None].to(device)
    probability = torch.zeros((channels, *full), device=device)
    count = torch.zeros(full, device=device)
    starts = list(product(*(range(0, size - patch + 1, stride) for size in full)))
    was_training = net.training
    net.eval()
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                             enabled=torch.device(device).type == "cuda"):
            for offset in range(0, len(starts), batch):
                slices = [tuple(slice(first, first + patch) for first in start)
                          for start in starts[offset:offset + batch]]
                pieces = [x[(slice(None), slice(None), *sl)] for sl in slices]
                windows = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
                logits = net(windows).float()
                if logits.ndim == len(shape) + 1:
                    logits = logits[:, None]
                predictions = logits.sigmoid()
                for sl, pred in zip(slices, predictions):
                    probability[(slice(None), *sl)] += pred
                    count[sl] += 1
        result = (probability / count)[(slice(None), *original)].cpu().numpy()
    finally:
        net.train(was_training)
    return result[0] if channels == 1 else result
