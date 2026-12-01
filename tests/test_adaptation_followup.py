"""Checks for the two normalization-based adaptation baselines."""

import numpy as np
import torch
from torch import nn

from scripts.run_adaptation_followup import adapt_adabn, adapt_tent


def test_adabn_matches_population_moments_and_preserves_source():
    anchor = nn.Sequential(nn.BatchNorm2d(2)).eval()
    features = np.random.default_rng(42).normal(size=(17, 1024, 2)).astype(np.float32)
    features += np.array([2, 3], dtype=np.float32)
    adapted = adapt_adabn(anchor, features, torch.device("cpu"))
    torch.testing.assert_close(adapted[0].running_mean, torch.from_numpy(features.mean((0, 1))))
    torch.testing.assert_close(adapted[0].running_var, torch.from_numpy(features.var((0, 1))))
    torch.testing.assert_close(anchor[0].running_mean, torch.zeros(2))
    torch.testing.assert_close(adapted[0].weight, anchor[0].weight)
    assert not adapted.training


def test_offline_tent_updates_bn_affine_and_preserves_convolutions():
    torch.manual_seed(42)
    anchor = nn.Sequential(nn.Conv2d(2, 2, 1), nn.BatchNorm2d(2), nn.Conv2d(2, 1, 1)).eval()
    features = np.random.default_rng(42).normal(size=(3, 1024, 2)).astype(np.float32)
    adapted = adapt_tent(anchor, features, torch.device("cpu"), seed=42, steps=2)
    for index in (0, 2):
        torch.testing.assert_close(adapted[index].weight, anchor[index].weight)
        torch.testing.assert_close(adapted[index].bias, anchor[index].bias)
    assert not torch.equal(adapted[1].weight, anchor[1].weight)
    assert adapted[1].track_running_stats and not adapted.training
    torch.testing.assert_close(anchor[1].running_mean, torch.zeros(2))
