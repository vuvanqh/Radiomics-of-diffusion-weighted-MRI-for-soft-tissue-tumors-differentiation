"""Multi-Otsu thresholds learned from a training-cohort ADC histogram.

Multi-Otsu picks K-1 cut points that make the K resulting groups of the histogram as internally similar as
possible (it maximizes the between-group variance). The histogram is built over [p_lower, p_upper] of the
training values; values outside that range are clipped into the two outer bins rather than dropped, so extreme
voxels still add weight to the histogram. Assignment uses the raw values, so a held-out value beyond the
histogram range simply falls into the lowest or highest habitat.
"""

from __future__ import annotations

import numpy as np
from skimage.filters import threshold_multiotsu

from habitat_analysis.data_models import MultiOtsuFit


def fit_multiotsu_thresholds(
    values: np.ndarray, n_classes: int, n_bins: int, lower_percentile: float = 0.5, upper_percentile: float = 99.5
) -> MultiOtsuFit:
    values = np.asarray(values, dtype=np.float64).ravel()
    if np.unique(values).size < n_classes:
        raise ValueError(f"Need at least {n_classes} distinct values for {n_classes} classes")
    low, high = np.percentile(values, [lower_percentile, upper_percentile])
    if not high > low:
        raise ValueError("Histogram range is empty: the percentile bounds coincide")
    clipped = np.clip(values, low, high)
    counts, edges = np.histogram(clipped, bins=n_bins, range=(low, high))
    centers = (edges[:-1] + edges[1:]) / 2
    thresholds = threshold_multiotsu(hist=(counts, centers), classes=n_classes)
    if np.unique(thresholds).size != n_classes - 1:
        raise ValueError("Multi-Otsu returned duplicate thresholds")
    return MultiOtsuFit(
        thresholds=np.asarray(thresholds, dtype=np.float64),
        histogram_range=(float(low), float(high)),
        n_bins=n_bins,
        clipped_fraction=float(np.mean((values < low) | (values > high))),
    )


def assign_by_thresholds(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Habitat label 1..K = 1 + number of thresholds strictly below the value (ties go to the lower habitat)."""
    return 1 + np.searchsorted(thresholds, values, side="left")
