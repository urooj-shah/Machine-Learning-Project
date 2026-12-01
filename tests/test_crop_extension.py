import numpy as np
import pytest
import torch

from scripts.run_crop_extension import BUCKETS, STRATA_MASS, draw_indices, interpolate, visibility_bucket


def test_visibility_uses_original_truncation_and_resized_label():
    assert visibility_bucket(100, 0, 0, 1000) == "background"
    assert visibility_bucket(100, 70, 5, 1000) == "partial"
    assert visibility_bucket(100, 100, 40, 1000) == "small"
    assert visibility_bucket(100, 100, 41, 1000) == "intact"
    assert visibility_bucket(100, 1, 0, 1000) == "background"


def test_seeded_stratification_matches_category_mass():
    labels = np.repeat(BUCKETS, [8, 4, 1, 2])
    draws = draw_indices(labels,10000,42,True)
    np.testing.assert_array_equal(draws,draw_indices(labels,10000,42,True))
    observed = np.array([(labels[draws] == name).mean() for name in BUCKETS])
    np.testing.assert_allclose(observed,STRATA_MASS,atol=.015)
    with pytest.raises(ValueError):
        draw_indices(labels[labels!="small"],100,42,True)


def test_model_midpoints_isolate_parameters_and_running_statistics():
    source = torch.nn.BatchNorm2d(2)
    target = torch.nn.BatchNorm2d(2)
    with torch.no_grad():
        target.weight.fill_(3)
        target.running_mean.fill_(4)
        target.running_var.fill_(5)
        target.num_batches_tracked.fill_(10)
    both = interpolate(source,target,"all_midpoint")
    params = interpolate(source,target,"parameter_midpoint")
    stats = interpolate(source,target,"batchnorm_midpoint")
    assert torch.equal(both.weight,params.weight) and torch.all(both.weight==2)
    assert torch.equal(stats.weight,target.weight) and torch.all(target.weight==3)
    assert torch.equal(both.running_mean,stats.running_mean) and torch.all(both.running_mean==2)
    assert torch.equal(both.running_var,stats.running_var) and torch.all(both.running_var==3)
    assert torch.equal(params.running_mean,target.running_mean)
    assert both.num_batches_tracked.item()==10
    assert torch.all(source.running_mean==0) and torch.all(target.running_mean==4)
    assert not both.training
