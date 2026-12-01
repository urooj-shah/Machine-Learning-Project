import numpy as np

from scripts.run_confidence_agreement import (
    NEW_METHODS, PAIR, assignments_from_predictions, matched_selection,
)


def test_rankings_can_differ_while_preserving_the_agreement_budget():
    prob = np.array([0.51, 0.99, 0.72, 0.09, 0.48, 0.23], dtype=np.float32)
    peer = np.array([True, False, True, True, True, False])
    anchor, selected = assignments_from_predictions(prob, peer)
    assert len({chosen.tobytes() for chosen in selected.values()}) == 3
    for method in NEW_METHODS:
        for predicted in (True, False):
            pixels = anchor == predicted
            assert selected[method][pixels].sum() == selected[PAIR][pixels].sum()


def test_matching_handles_ties_and_classes_with_no_agreement():
    anchor = np.array([True, False, True, False, True])
    agreed = np.array([False, False, False, False, True])
    selected = matched_selection(anchor, agreed, np.ones(anchor.size))
    np.testing.assert_array_equal(selected, [True, False, False, False, False])
    np.testing.assert_array_equal(matched_selection(anchor, np.ones_like(anchor), np.ones(5)),
                                  np.ones_like(anchor))
