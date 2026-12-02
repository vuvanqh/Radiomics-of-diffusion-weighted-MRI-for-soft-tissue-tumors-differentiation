"""Habitat splitters: the shared interface and the five benchmark methods."""

from habitat_analysis.splitters.base import (
    HabitatSplitter,
    failed_split_result,
    labels_volume_from_valid_voxels,
    split_result_from_labels,
)
from habitat_analysis.splitters.cohort import CohortGMMSplitter, CohortKMeansSplitter, CohortMultiOtsuSplitter
from habitat_analysis.splitters.depth_shells import DepthShellSplitter
from habitat_analysis.splitters.per_tumor import PerTumorGMMSplitter

COHORT_METHOD_IDS = ("cohort_gmm", "cohort_multiotsu", "cohort_kmeans")

__all__ = [
    "COHORT_METHOD_IDS",
    "CohortGMMSplitter",
    "CohortKMeansSplitter",
    "CohortMultiOtsuSplitter",
    "DepthShellSplitter",
    "HabitatSplitter",
    "PerTumorGMMSplitter",
    "failed_split_result",
    "labels_volume_from_valid_voxels",
    "split_result_from_labels",
]
