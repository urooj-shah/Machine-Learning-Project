"""Regression checks for the two agreement rules."""

from itertools import product

import numpy as np

from scripts.run_resolution_aware import agreement_weights, resolution_aware_weights


def test_one_peer_recovers_the_original_rule():
    anchor = np.array([False, False, True, True])
    peer = np.array([False, True, False, True])
    expected = np.where(anchor == peer, 1.0, 0.1).astype(np.float32)
    np.testing.assert_array_equal(agreement_weights(anchor, peer), expected)


def test_resolution_aware_weights_only_boost_corroborated_foreground():
    anchor, peer_448, peer_224 = np.array(list(product([False, True], repeat=3))).T
    symmetric = agreement_weights(anchor, peer_448, peer_224)
    aware = resolution_aware_weights(anchor, peer_448, peer_224, symmetric)
    np.testing.assert_allclose(symmetric, [1.0, 0.55, 0.55, 0.1, 0.1, 0.55, 0.55, 1.0])
    np.testing.assert_allclose(aware, [1.0, 0.55, 0.55, 0.1, 0.1, 0.55, 0.775, 1.0])
    np.testing.assert_array_equal(anchor, [False] * 4 + [True] * 4)
