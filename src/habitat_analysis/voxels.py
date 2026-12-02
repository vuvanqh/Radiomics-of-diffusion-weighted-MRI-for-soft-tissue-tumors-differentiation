"""Choosing which voxels enter a fit or an evaluation, reproducibly.

Every random choice uses a generator seeded by (global seed, patient ID), so a patient's sample does not depend
on which other patients are in the same fold or on the order they are processed.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np

from habitat_analysis.data_models import PatientCase


def patient_rng(seed: int, patient_id: str, purpose: str = "") -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(f"{patient_id}|{purpose}".encode())])


def adc_features(case: PatientCase, flat_indices: np.ndarray | None = None) -> np.ndarray:
    """ADC values as an (n_samples, 1) feature matrix, for all valid voxels or the given flat indices."""
    if flat_indices is None:
        flat_indices = case.valid_voxel_flat_indices()
    return case.adc.ravel()[flat_indices].astype(np.float32)[:, None]


def sample_flat_indices(case: PatientCase, max_voxels: int | None, seed: int, purpose: str) -> np.ndarray:
    """Sorted flat indices of up to ``max_voxels`` valid voxels (all of them when ``max_voxels`` is None)."""
    indices = case.valid_voxel_flat_indices()
    if max_voxels is None or indices.size <= max_voxels:
        return indices
    chosen = patient_rng(seed, case.patient_id, purpose).choice(indices, size=max_voxels, replace=False)
    return np.sort(chosen)


def sample_cohort_voxels(
    cases: Sequence[PatientCase], voxels_per_patient: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Equal-per-patient pooled sample: up to ``voxels_per_patient`` valid voxels from each training patient.

    Pooling every voxel would let the largest tumors (up to ~80k voxels) outweigh the smallest (~100) by
    hundreds to one; capping each patient's contribution keeps the cohort model a model of patients.
    Returns (features of shape (n, 1), patient_id of each row).
    """
    features, owners = [], []
    for case in cases:
        indices = sample_flat_indices(case, voxels_per_patient, seed, "cohort_sample")
        features.append(adc_features(case, indices))
        owners.append(np.full(indices.size, case.patient_id))
    return np.concatenate(features), np.concatenate(owners)


def reference_voxel_indices(case: PatientCase, max_voxels: int | None, seed: int) -> np.ndarray:
    """The fixed voxel set on which every refit of a stability comparison is scored for this patient."""
    return sample_flat_indices(case, max_voxels, seed, "stability_reference")
