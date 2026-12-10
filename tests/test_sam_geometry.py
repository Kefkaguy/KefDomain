import numpy as np
import pytest

from scripts.sam_geometry import expand_mask, prompt_matches


def test_crop_detection_restores_reference_pixel_coordinates():
    mask = np.array([[True, False], [False, True]])
    expanded = expand_mask(mask, (8, 6), (3, 1, 5, 3))

    assert expanded.shape == (6, 8)
    assert np.argwhere(expanded).tolist() == [[1, 3], [2, 4]]
    with pytest.raises(ValueError, match="Unexpected SAM mask shape"):
        expand_mask(mask, (8, 6), (3, 1, 7, 3))


def test_box_prompt_rejects_mask_that_spills_outside_detection():
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:7, 5:10] = True

    assert prompt_matches(mask, [5, 3, 10, 7])
    assert not prompt_matches(mask, [5, 3, 7, 7])
