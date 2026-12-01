"""Binary directional boundary loss inspired by Wang et al., AAAI 2022."""

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F


# Index 8 is the center and wins any tie in nearest-boundary distance.
OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def boundary_geometry(masks, weights=None):
    distance = np.zeros(masks.shape, dtype=np.float32)
    trusted = np.ones(masks.shape, dtype=bool)
    for i, mask in enumerate(masks):
        edge = np.zeros_like(mask, dtype=bool)
        edge[:-1, :] |= mask[:-1, :] != mask[1:, :]
        edge[:, :-1] |= mask[:, :-1] != mask[:, 1:]
        if not edge.any():
            trusted[i] = False
            continue
        if weights is None:
            distance[i] = ndimage.distance_transform_edt(~edge)
        else:
            d, nearest = ndimage.distance_transform_edt(~edge, return_indices=True)
            distance[i] = d
            reliable_edge = ndimage.minimum_filter(weights[i], size=3, mode="nearest") >= .99
            trusted[i] = reliable_edge[tuple(nearest)]
    return distance, trusted


def directional_boundary(logits, distances, reliable):
    """Train only center logits. Directions compete via neighbor-to-center KL."""
    paired = torch.cat((torch.zeros_like(logits), logits), dim=1).log_softmax(dim=1)
    logp = paired.detach()
    ud = F.kl_div(logp[:, :, 1:], logp[:, :, :-1], reduction="none", log_target=True).sum(1)
    lr = F.kl_div(logp[:, :, :, 1:], logp[:, :, :, :-1], reduction="none", log_target=True).sum(1)
    strength = F.pad(ud, (0, 0, 0, 1)) + F.pad(lr, (0, 1, 0, 0))
    batch, h, w = strength.shape
    k = max(1, h * w // 100)
    flattened = strength.reshape(batch, -1)
    strongest = flattened.topk(k, dim=1).values[:, -1].clamp_min(1e-5)
    selected = F.max_pool2d((strength > strongest[:, None, None]).float()[:, None], 3, 1, 1)[:, 0].bool()
    distance = distances[:, 0]
    keep = selected & reliable[:, 0] & (distance > 0)
    n, y, x = torch.where(keep)
    if n.numel() == 0:
        return logits.sum() * 0
    neighbors = torch.as_tensor(OFFSETS, device=logits.device)
    ys, xs = y[:, None]+neighbors[:, 0], x[:, None]+neighbors[:, 1]
    valid = ys.ge(0) & ys.lt(h) & xs.ge(0) & xs.lt(w)
    ys, xs = ys.clamp(0, h-1), xs.clamp(0, w-1)
    d = distance[n[:, None], ys, xs].masked_fill(~valid, torch.inf)
    nearest, directions = d.min(dim=1)
    displaced = nearest < distance[n, y, x]
    if not displaced.any():
        return logits.sum() * 0
    log_neighbors = logp.permute(0, 2, 3, 1)[n[:, None], ys, xs]
    center = paired.permute(0, 2, 3, 1)[n, y, x, None, :]
    divergence = (log_neighbors.exp() * (log_neighbors - center)).sum(-1).clamp_min(0)
    objective = F.cross_entropy(divergence[displaced], directions[displaced], reduction="none", label_smoothing=.2)
    return (objective * (distance[n, y, x][displaced] / 20.).clamp(max=1)).mean()
