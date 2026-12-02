import numpy as np

from conftest import make_case
from habitat_analysis.splitters.depth_shells import DepthShellSplitter, relative_depth_bands, tumor_depth_mm


def test_anisotropic_box_depths_are_hand_checkable():
    # Whole image is tumor; padding puts the surface just outside each face.
    # spacing (x, y, z) = (1, 2, 5) mm, so array sampling (z, y, x) = (5, 2, 1).
    tumor = np.ones((5, 7, 13), bool)
    depth = tumor_depth_mm(tumor, (5.0, 2.0, 1.0))
    # (z, y, x): distance to each face = (steps to the outside) * spacing; depth is the smallest.
    assert depth[0, 3, 6] == 5.0  # one slice from the top face: z decides (y would be 8, x would be 7)
    assert depth[2, 0, 6] == 2.0  # edge row in y
    assert depth[2, 3, 0] == 1.0  # edge column in x
    assert depth[2, 3, 6] == 7.0  # center: x decides (z 15, y 8, x 7)
    # Passing spacing in the wrong (x, y, z) order would give depth[0, 3, 6] == 1.0.
    assert tumor_depth_mm(tumor, (1.0, 2.0, 5.0))[0, 3, 6] == 1.0


def test_single_slice_depth_uses_in_plane_distances_only():
    tumor = np.ones((1, 7, 9), bool)
    depth = tumor_depth_mm(tumor, (4.0, 1.0, 1.0))
    assert depth[0, 3, 4] == 4.0  # 4 steps in y or x, not limited by the single 4 mm slice


def test_relative_bands_run_from_rim_to_core():
    tumor = np.zeros((9, 21, 21), bool)
    z, y, x = np.indices(tumor.shape)
    tumor[((z - 4) * 3) ** 2 + (y - 10) ** 2 + (x - 10) ** 2 <= 81] = True
    depth = tumor_depth_mm(tumor, (3.0, 1.0, 1.0))
    bands = relative_depth_bands(depth, tumor, 3)
    assert bands[4, 10, 10] == 3 and bands[4, 10, 1] == 1
    assert set(np.unique(bands[tumor])) == {1, 2, 3}
    assert np.all(bands[~tumor] == 0)


def test_internal_missing_adc_hole_does_not_create_an_artificial_rim():
    adc = np.full((7, 21, 21), 1000.0)
    tumor = np.ones(adc.shape, bool)
    valid_with_hole = tumor.copy()
    valid_with_hole[2:5, 8:13, 8:13] = False
    spacing_xyz = (1.0, 1.0, 3.0)
    without_hole = DepthShellSplitter(3).transform(make_case("P001", adc, tumor, tumor, spacing_xyz))
    with_hole = DepthShellSplitter(3).transform(make_case("P001", adc, tumor, valid_with_hole, spacing_xyz))
    still_valid = valid_with_hole
    assert np.array_equal(with_hole.habitat_labels[still_valid], without_hole.habitat_labels[still_valid])
    assert np.all(with_hole.habitat_labels[~valid_with_hole] == 0)
