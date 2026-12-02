import numpy as np
import pytest

from conftest import bimodal_case, make_case
from habitat_analysis.data_models import SplitStatus
from habitat_analysis.splitters import (
    CohortGMMSplitter,
    CohortKMeansSplitter,
    CohortMultiOtsuSplitter,
    DepthShellSplitter,
    PerTumorGMMSplitter,
)
from habitat_analysis.clustering.thresholding import assign_by_thresholds

COHORT_CLASSES = (CohortGMMSplitter, CohortKMeansSplitter, CohortMultiOtsuSplitter)


def training_cohort():
    return [bimodal_case(f"P{i:03d}", 600, 1800, seed=i) for i in range(1, 7)]


def all_splitters(n_habitats):
    cohort = [cls(n_habitats, min_valid_voxels=20).fit(training_cohort()) for cls in COHORT_CLASSES]
    return cohort + [PerTumorGMMSplitter(n_habitats, min_valid_voxels=20), DepthShellSplitter(n_habitats, 20)]


@pytest.mark.parametrize("n_habitats", [2, 3, 4, 5])
def test_label_contract_holds_for_every_method(n_habitats):
    case = bimodal_case("P050", 700, 1500, seed=50)
    valid = case.valid_adc_mask.copy()
    valid[0, :3, :] = False  # some tumor voxels without usable ADC
    case = make_case("P050", case.adc, case.tumor_mask, valid)
    for splitter in all_splitters(n_habitats):
        result = splitter.transform(case)
        assert result.status == SplitStatus.SUCCESS, (splitter.method_id, result.metadata)
        assert np.all(result.habitat_labels[~case.valid_adc_mask] == 0)
        inside = result.habitat_labels[case.valid_adc_mask]
        assert inside.min() >= 1 and inside.max() <= n_habitats
        assert sorted(result.habitat_voxel_counts) == list(range(1, n_habitats + 1))
        assert sum(result.habitat_voxel_counts.values()) == case.n_valid_voxels


@pytest.mark.parametrize("cls", COHORT_CLASSES)
def test_held_out_patient_can_lack_a_cohort_habitat_without_failing(cls):
    splitter = cls(2, min_valid_voxels=20).fit(training_cohort())
    rng = np.random.default_rng(0)
    only_low = make_case("P099", 600 + rng.normal(0, 40, (4, 10, 10)))
    result = splitter.transform(only_low)
    assert result.status == SplitStatus.SUCCESS
    assert result.habitat_voxel_counts[2] == 0 and result.habitat_voxel_counts[1] == only_low.n_valid_voxels


def test_constant_and_tiny_tumors_fail_explicitly():
    constant = make_case("P001", np.full((3, 10, 10), 1000.0))
    tiny = make_case("P002", np.arange(10, dtype=float).reshape(1, 2, 5) * 100 + 500)
    results = PerTumorGMMSplitter(3, min_valid_voxels=20).transform_many([constant, tiny])
    assert results[0].status == SplitStatus.FAILED_DEGENERATE and results[0].habitat_labels is None
    assert results[1].status == SplitStatus.FAILED_TOO_FEW_VOXELS
    for splitter in all_splitters(3):
        assert splitter.transform(tiny).status == SplitStatus.FAILED_TOO_FEW_VOXELS


def test_cohort_fit_on_constant_training_data_fails_every_transform():
    flat = [make_case(f"P00{i}", np.full((3, 10, 10), 1000.0)) for i in range(1, 4)]
    for cls in COHORT_CLASSES:
        splitter = cls(3, min_valid_voxels=20).fit(flat)
        result = splitter.transform(bimodal_case("P010", 600, 1800, seed=1))
        assert result.status == SplitStatus.FAILED_DEGENERATE


def test_habitats_are_ordered_by_increasing_adc():
    case = bimodal_case("P020", 2000, 500, seed=3)  # high values first in the array
    for splitter in all_splitters(2)[:4]:  # the ADC-based methods
        labels = splitter.transform(case).habitat_labels
        assert case.adc[labels == 1].mean() < case.adc[labels == 2].mean(), splitter.method_id


def test_per_tumor_batching_matches_one_at_a_time():
    # K=2 on two-mode data is well posed. With more components than modes the likelihood has a flat ridge and
    # float32 summation order (which depends on the padded length) can move where EM stops; that sensitivity
    # is real and is what seed stability measures, so it is not tested as exact equality here.
    cases = [bimodal_case(f"P{i:03d}", 500 + 50 * i, 1600, seed=i, shape=(2 + i, 12, 12)) for i in range(1, 6)]
    batched = PerTumorGMMSplitter(2, min_valid_voxels=20).transform_many(cases)
    single = [PerTumorGMMSplitter(2, min_valid_voxels=20).transform(c) for c in cases]
    tiny_batches = PerTumorGMMSplitter(2, min_valid_voxels=20, max_batch_elements=1).transform_many(cases)
    for a, b, c in zip(batched, single, tiny_batches):
        assert np.array_equal(a.habitat_labels, b.habitat_labels) and np.array_equal(a.habitat_labels, c.habitat_labels)


def test_threshold_ties_go_to_the_lower_habitat_and_extremes_to_the_outer_habitats():
    thresholds = np.array([1000.0, 2000.0])
    assert assign_by_thresholds(np.array([-5.0, 999.0, 1000.0, 1000.1, 2000.0, 9999.0]), thresholds).tolist() == [
        1, 1, 1, 2, 2, 3]


def test_depth_shells_are_deterministic():
    case = bimodal_case("P030", 700, 1500, seed=5)
    first, second = DepthShellSplitter(4).transform(case), DepthShellSplitter(4).transform(case)
    assert np.array_equal(first.habitat_labels, second.habitat_labels)
