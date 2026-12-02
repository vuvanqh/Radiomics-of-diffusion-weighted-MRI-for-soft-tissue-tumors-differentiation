"""Geometric depth shells: habitats defined by position inside the tumor, not by ADC.

Each tumor is cut into K onion-like layers by relative depth below its surface (1 = rim, K = core). This tests
whether location alone carries information. The shells are geometric regions; an ADC map and a mask are not
enough to say which layer is, for example, necrotic or viable tissue.

Depth of a voxel = Euclidean distance (mm, real voxel spacing) to the center of the nearest voxel outside the
tumor. It is always computed from the anatomical tumor mask, never from the valid-ADC mask: a pocket of
missing ADC inside the tumor is not a tumor surface.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from habitat_analysis.data_models import PatientCase, SplitResult
from habitat_analysis.splitters.base import HabitatSplitter, split_result_from_labels


def tumor_depth_mm(tumor_mask_zyx: np.ndarray, spacing_zyx: tuple[float, float, float]) -> np.ndarray:
    """Depth of every tumor voxel (0 outside the tumor).

    The mask is padded with one background voxel on every side, so a tumor cut off by the image edge gets its
    rim there (we cannot see whether it continues). Single-slice scans use in-plane (y, x) distances only;
    padding along z would make every voxel lie one slice from the surface.
    """
    mask = tumor_mask_zyx.astype(bool)
    if mask.shape[0] == 1:
        padded = np.pad(mask[0], 1)
        depth_2d = ndimage.distance_transform_edt(padded, sampling=spacing_zyx[1:])[1:-1, 1:-1]
        return depth_2d[None]
    padded = np.pad(mask, 1)
    return ndimage.distance_transform_edt(padded, sampling=spacing_zyx)[1:-1, 1:-1, 1:-1]


def relative_depth_bands(depth_mm: np.ndarray, tumor_mask_zyx: np.ndarray, n_bands: int) -> np.ndarray:
    """Split each tumor into ``n_bands`` equal-width bands of relative depth: 1 = rim ... n_bands = core.

    Relative depth r = depth / (maximum depth in this patient), in (0, 1]; band = ceil(r * n_bands).
    Disconnected tumor parts share the patient-wide maximum, so a small satellite part stays in the outer bands.
    """
    mask = tumor_mask_zyx.astype(bool)
    bands = np.zeros(mask.shape, dtype=np.int16)
    max_depth = depth_mm[mask].max()
    relative = depth_mm[mask] / max_depth
    bands[mask] = np.clip(np.ceil(relative * n_bands), 1, n_bands).astype(np.int16)
    return bands


class DepthShellSplitter(HabitatSplitter):
    method_id = "depth_shells"

    def transform(self, case: PatientCase) -> SplitResult:
        if (failure := self._too_few_voxels(case)) is not None:
            return failure
        depth = tumor_depth_mm(case.tumor_mask, case.spacing_zyx)
        bands = relative_depth_bands(depth, case.tumor_mask, self.n_habitats)
        habitat_labels = np.where(case.valid_adc_mask, bands, 0)  # depth from anatomy, labels only where ADC is usable
        max_depth = float(depth[case.tumor_mask].max())
        return split_result_from_labels(
            case, self.method_id, self.n_habitats, habitat_labels,
            {
                "max_depth_mm": max_depth,
                "band_edges_mm": (max_depth * np.arange(self.n_habitats + 1) / self.n_habitats).tolist(),
                "single_slice_depth_2d": case.is_single_slice,
            },
        )
