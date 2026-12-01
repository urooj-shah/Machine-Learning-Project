import numpy as np
import pandas as pd
import torch

from scripts.recall_boundary import boundary_geometry, directional_boundary
from scripts.recall_metrics import from_counts, histogram_pr, probability_histogram
from scripts.recall_training import apply_repair, ranked_indices, weighted_tversky, weights_at


def test_foreground_metrics_keep_empty_and_area_rules_separate():
    measured = from_counts(pd.DataFrame({
        "tp": [2, 0, 0, 0], "fp": [3, 5, 0, 1], "fn": [5, 2, 0, 0],
        "pixels": [1000, 1000, 1000, 100], "is_pos": [True, True, False, False],
    }))
    assert measured.f2.iloc[0] == 10/33
    assert list(measured.dice) == [1/3, 0., 1., 0.]
    assert not measured.sensitivity.iloc[0]  # Exactly 0.5% does not pass
    assert measured.localized_any.iloc[0]
    assert not measured.localized_any.iloc[1]
    assert np.isnan(measured.recall.iloc[2])
    assert measured.specificity.iloc[2] and not measured.specificity.iloc[3]


def test_histogram_ap_respects_score_ties_and_empty_truth():
    hist = probability_histogram(np.array([.9, .5, .5, .2]), np.array([True, True, False, False]))
    _, _, ap = histogram_pr(hist)
    assert np.isclose(ap, (1+2/3)/2)
    assert np.isnan(histogram_pr(hist * np.array([[1], [0]]))[2])


def test_balanced_tversky_is_existing_soft_dice():
    rng = torch.Generator().manual_seed(1)
    logits = torch.randn((3, 1, 8, 8), generator=rng)
    masks = torch.rand(logits.shape, generator=rng).gt(.7).float()
    weights = torch.rand(logits.shape, generator=rng) + .1
    prob = logits.sigmoid()
    axes = (1, 2, 3)
    old = 1 - ((2 * (prob * masks * weights).sum(axes) + 1)
               / ((prob * weights).sum(axes) + (masks * weights).sum(axes) + 1)).mean()
    torch.testing.assert_close(weighted_tversky(logits, masks, weights, .5), old)


def test_ranked_foreground_and_repair_are_controlled():
    anchor = np.array([[[True, False], [True, False]]])
    order = ranked_indices(anchor, np.array([[[.1, .9], [.2, .9]]]), 42)
    assert list(order) == [2, 0]
    assert weights_at(anchor, order[:1]).tolist() == [[[np.float32(.1), 1.], [1., 1.]]]
    add, remove = ~anchor, np.array([[[False, False], [True, False]]])
    assert apply_repair(anchor, add, remove, "bidirectional").sum() == 3


def test_boundary_has_gradient_when_displaced_and_zero_without_targets():
    truth = np.zeros((1, 24, 24), dtype=bool)
    logits = torch.full((1, 1, 24, 24), -3.)
    logits[..., 8:18, 8:18] = 5
    logits.requires_grad_(True)
    for empty in (True, False):
        if not empty:
            truth[0, 6:16, 6:16] = True
        d, r = boundary_geometry(truth)
        loss = directional_boundary(logits, torch.from_numpy(d[:, None]), torch.from_numpy(r[:, None]))
        assert loss.isfinite()
        assert bool(loss > 0) != empty
        loss.backward()
    assert logits.grad.abs().sum() > 0
