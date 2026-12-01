import numpy as np

from scripts.global_local_regions import propose, refine, sufficient_threshold
from scripts.global_local_views import AGGREGATORS, GEOMETRIES, crop_boxes, original_box, stitch


def test_every_supported_crop_grid_covers_the_full_image():
    for geometry in GEOMETRIES.values():
        boxes = crop_boxes(*geometry)
        maps, votes, coverage = stitch(boxes, [np.full((5, 5), .8)]*len(boxes))
        assert coverage.min() == 1
        assert coverage.max() > 1
        np.testing.assert_allclose(maps, .8, rtol=1e-6)
        np.testing.assert_array_equal(coverage, votes)
        assert original_box(boxes[0], (1920, 1080))[:2] == (0, 0)
        assert original_box(boxes[-1], (1920, 1080))[2:] == (1920, 1080)


def test_maximum_and_consensus_distinguish_single_view_from_overlap():
    boxes = crop_boxes(*GEOMETRIES["grid2"])
    maps, votes, coverage = stitch(boxes, [np.full((4, 4), p) for p in (.9, .2, .2, .2)])
    assert maps[AGGREGATORS.index("max"), 120, 120] >= .5
    assert coverage[120, 120] == 4 and votes[120, 120] == 1
    assert maps[AGGREGATORS.index("consensus"), 120, 120] < .5
    assert maps[AGGREGATORS.index("consensus"), 20, 20] >= .5


def test_region_gate_retains_small_components_and_distinguishes_extension():
    global_map = np.zeros((8,8),np.float32)
    global_map[0,0] = 1.
    local = np.zeros_like(global_map)
    local[0,1],local[6,6] = .8,.96
    coverage = np.full_like(local, 2)
    votes = np.where(local >= .5, 2, 0)
    regions = propose(global_map,local,votes,coverage)
    assert regions.area.tolist() == [1,1]
    assert regions.extension.tolist() == [True,False]
    selected = regions.select("confidence", .9)
    labels,weights = refine(global_map,local,regions,selected,True,True)
    assert labels[0,0] == weights[0,0] == 1
    assert labels[0,1] == 0.
    assert .5 < labels[6,6] < 1. and .1 < weights[6,6] < 1.


def test_calibration_counts_tied_regions_together_and_retains_true_foreground():
    rule = sufficient_threshold([.8,.8,.6,.2],[10,10,20,10],[9,0,10,3])
    assert rule["threshold"] == .6 and rule["retained_true_fraction"] == 19/22
    assert sufficient_threshold([.5],[1],[0])["precision"] is None
