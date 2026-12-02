# Adding a habitat method

New methods (for example the three additional methods in the benchmark grid) plug into the same interface,
so the existing evaluation, logging and comparison work unchanged.

## 1. Load resampled patients

```python
from habitat_analysis.volume_io import load_resampled_case
case = load_resampled_case("data/resampled", "P001")
case.adc             # (z, y, x) float32, ADC in 1e-6 mm^2/s
case.tumor_mask      # (z, y, x) bool, anatomical tumor
case.valid_adc_mask  # (z, y, x) bool, tumor voxels with usable ADC (subset of tumor_mask)
case.spacing_xyz     # SimpleITK order; use case.spacing_zyx for array operations
case.valid_voxel_flat_indices()  # flat indices of usable voxels, ascending
```

## 2. Implement `HabitatSplitter`

```python
from habitat_analysis.data_models import SplitStatus
from habitat_analysis.splitters import (
    HabitatSplitter, failed_split_result, labels_volume_from_valid_voxels, split_result_from_labels,
)

class MyMethodSplitter(HabitatSplitter):
    method_id = "my_method"                       # use the ID agreed in habitat_methods.md

    def fit(self, training_cases):                # omit if nothing is learned from other patients
        ...
        return self

    def transform(self, case):
        if (failure := self._too_few_voxels(case)) is not None:
            return failure
        labels = ...                              # 1..K for each valid voxel, in valid_voxel_flat_indices() order
        volume = labels_volume_from_valid_voxels(case, labels)
        return split_result_from_labels(case, self.method_id, self.n_habitats, volume, {"my_detail": 1})
```

The contract, enforced by `split_result_from_labels`:
- the label volume has the ADC grid shape; it is `0` outside `valid_adc_mask` and `1..K` inside
- `habitat_voxel_counts` always has keys `1..K` (zeros included)
- order habitats by a documented rule, e.g. increasing mean ADC
- an unusable case returns `failed_split_result(...)` with a status and reason; never raise for a single bad
  patient

## 3. Reuse the clustering code with more features

`habitat_analysis.torch_clustering` fits batched GMM and K-means on `(n_samples, n_features)` on GPU or CPU:

```python
import numpy as np
from habitat_analysis.clustering.torch_clustering import pad_batch, fit_gaussian_mixture, predict_gaussian_mixture, to_ordered_habitats

features = np.column_stack([adc_values, local_entropy])          # (n_voxels, 2)
x, mask = pad_batch([features], device)                          # one or many tumors
fit = fit_gaussian_mixture(x, mask, n_components=3, seed=42)
labels = to_ordered_habitats(predict_gaussian_mixture(x, fit), fit.means[..., 0])  # order by feature 0 (ADC)
```

GMM handles features with different units itself, because diagonal covariance is equivalent under
per-feature scaling. K-means does **not**: standardize or weight the features yourself first.

## 4. Evaluate with the shared functions

```python
from habitat_analysis.data_models import AssignmentSet
from habitat_analysis.evaluation import separation_metrics, habitat_availability, habitat_fragmentation, adjusted_rand_stability
labels = result.habitat_labels.ravel()[case.valid_voxel_flat_indices()]
separation_metrics(labels, my_features_or_adc, max_samples=2000, seed=42, sample_key=case.patient_id)
habitat_availability(results, n_habitats=3)
habitat_fragmentation(result.habitat_labels, n_habitats=3)   # pieces per habitat, largest-piece share
adjusted_rand_stability([AssignmentSet.from_result(r, reference_indices) for r in refit_results])
```

Pass `adc_features(case)` as the features to compare with the baseline methods in the shared ADC space. You
can also report your own feature space; record which one in `separation_feature_space`.

## 5. Run through the benchmark

Add a branch for it in `benchmark.build_splitter` and add the ID to `benchmark.methods` in the config. The
runner then produces the same tables, so `compare_methods.py --runs <baseline run> <your run>` can show all
methods side by side.

A complete minimal example: `uv run python examples/split_and_evaluate_one_patient.py P001`.
