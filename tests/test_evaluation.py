import numpy as np
import pytest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from conftest import requires_cuda
from habitat_analysis.data_models import AssignmentSet, SplitResult, SplitStatus
from habitat_analysis.evaluation import (
    adjusted_rand_stability,
    habitat_availability,
    habitat_fragmentation,
    separation_metrics,
)


def labelled_data(n_features):
    rng = np.random.default_rng(0)
    labels = rng.integers(1, 4, 900)
    features = rng.normal(0, 1, (900, n_features)) + labels[:, None] * 2.0 + 1000.0
    return labels, features


@pytest.mark.parametrize("n_features", [1, 3])
def test_separation_metrics_match_scikit_learn(n_features):
    labels, features = labelled_data(n_features)
    ours = separation_metrics(labels, features, max_samples=None)
    assert ours["silhouette"] == pytest.approx(silhouette_score(features, labels), rel=1e-4)
    assert ours["calinski_harabasz"] == pytest.approx(calinski_harabasz_score(features, labels), rel=1e-4)
    assert ours["davies_bouldin"] == pytest.approx(davies_bouldin_score(features, labels), rel=1e-4)


@requires_cuda
def test_separation_metrics_on_gpu_match_cpu():
    labels, features = labelled_data(1)
    cpu = separation_metrics(labels, features, max_samples=None, device="cpu")
    gpu = separation_metrics(labels, features, max_samples=None, device="cuda")
    for name in ("silhouette", "calinski_harabasz", "davies_bouldin"):
        assert gpu[name] == pytest.approx(cpu[name], rel=1e-4)


def test_separation_metrics_are_undefined_for_one_habitat_and_sampling_is_reproducible():
    one = separation_metrics(np.ones(50, int), np.random.default_rng(0).normal(size=(50, 1)))
    assert np.isnan(one["silhouette"]) and one["undefined_reason"]
    labels, features = labelled_data(1)
    a = separation_metrics(labels, features, max_samples=200, seed=1, sample_key="P001")
    b = separation_metrics(labels, features, max_samples=200, seed=1, sample_key="P001")
    assert a == b and a["n_samples_used"] == 200


def test_adjusted_rand_stability_uses_identical_voxels():
    indices = np.array([3, 8, 15, 40])
    first = AssignmentSet("P001", indices, np.array([1, 1, 2, 2]))
    renamed = AssignmentSet("P001", indices.copy(), np.array([2, 2, 1, 1]))  # same partition, other names
    assert adjusted_rand_stability([first, renamed]) == {"ari_mean": 1.0, "ari_min": 1.0, "n_valid_refit_pairs": 1}
    shifted = AssignmentSet("P001", np.array([3, 8, 15, 41]), np.array([1, 1, 2, 2]))
    with pytest.raises(ValueError, match="identical reference voxels"):
        adjusted_rand_stability([first, shifted])
    with pytest.raises(ValueError, match="different patients"):
        adjusted_rand_stability([first, AssignmentSet("P002", indices, np.array([1, 1, 2, 2]))])
    assert adjusted_rand_stability([first])["n_valid_refit_pairs"] == 0


def result(counts, status=SplitStatus.SUCCESS):
    return SplitResult("P001", "m", len(counts), status, None, dict(enumerate(counts, start=1)))


def test_habitat_availability_denominator_is_successful_transforms_times_k():
    summary = habitat_availability(
        [result([10, 0, 90]), result([50, 45, 5]), result([0, 0, 0], SplitStatus.FAILED_DEGENERATE)], 3,
        tiny_fraction=0.01, tiny_min_voxels=10,
    )
    assert summary["n_requested_habitats"] == 6
    assert summary["n_empty_habitats"] == 1 and summary["empty_habitat_rate"] == pytest.approx(1 / 6)
    assert summary["pct_patients_with_empty_habitat"] == 50.0
    assert summary["n_tiny_habitats"] == 1  # the 5-voxel habitat; 10 is not below the 10-voxel limit
    assert summary["failed_transforms_by_status"] == {"failed_degenerate": 1}


def test_fragmentation_counts_pieces_and_largest_piece_share():
    labels = np.zeros((1, 10, 10), dtype=np.int16)
    labels[0, 0:2, 0:2] = 1   # habitat 1: two pieces of 4 and 12 voxels
    labels[0, 5:8, 5:9] = 1
    labels[0, 0:5, 7:9] = 2   # habitat 2: one piece; habitat 3: empty (ignored)
    result = habitat_fragmentation(labels, 3)
    assert result["mean_pieces_per_habitat"] == pytest.approx((2 + 1) / 2)
    assert result["largest_piece_share"] == pytest.approx((12 / 16 + 1.0) / 2)
    assert np.isnan(habitat_fragmentation(np.zeros((1, 4, 4), np.int16), 2)["largest_piece_share"])
