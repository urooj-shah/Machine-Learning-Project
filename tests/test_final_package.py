import numpy as np
import pandas as pd

from scripts.make_final_tables import holm, paired
from scripts.prepare_final_confirmation import groups_for


def test_holm_preserves_input_order_and_step_down_monotonicity():
    adjusted = holm([0.024, 0.001, 0.02, 0.9])
    np.testing.assert_allclose(adjusted, [0.06, 0.004, 0.06, 0.9])


def test_paired_inference_counts_images_and_reduces_seed_repeats():
    rows = pd.DataFrame({
        "site": ["C1"] * 4,
        "filename": ["one", "one", "two", "two"],
        "seed": [42, 43, 42, 43],
        "fold": [0, 0, 1, 1],
        "group": ["one", "one", "two", "two"],
        "dice": [.4, .5, .3, .2],
        "is_pos": [True] * 4,
    })
    reference = rows.assign(dice=[.3, .2, .3, .2])
    effect, low, high, _, unique, evaluations = paired(rows, reference)
    assert unique == 2 and evaluations == 4
    np.testing.assert_allclose([effect, low, high], [.1, 0, .2])


def test_sequence_groups_and_image_similarity_links_are_transitive():
    pixel = np.zeros((32, 32, 3), np.uint8)
    entities = [("a", "v1", 32, 32, "a", 0, pixel),
                ("b", "v1", 32, 32, "b", 0b11111, pixel),
                ("c", "v2", 32, 32, "c", 0b11111111, pixel)]
    groups, excluded, _ = groups_for(entities, [("previous", "a", "a", 0, pixel)], "CVC")
    assert groups[0] == groups[1] == groups[2]
    assert excluded == {0}
