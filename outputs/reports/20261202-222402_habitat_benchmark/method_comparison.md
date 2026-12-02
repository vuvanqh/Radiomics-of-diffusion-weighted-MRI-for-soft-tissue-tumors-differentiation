# Habitat method comparison

Runs: `20261202-222402_habitat_benchmark`

Median (interquartile range) over held-out patients where applicable. `n/a` = metric not defined or not applicable (see benchmark_results_reference.md).

## Silhouette (median over patients)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.589 (0.529-0.688) | 0.559 (0.475-0.634) | 0.527 (0.476-0.589) | 0.492 (0.449-0.563) |
| cohort_multiotsu | 0.589 (0.528-0.691) | 0.558 (0.482-0.629) | 0.53 (0.468-0.597) | 0.499 (0.446-0.569) |
| cohort_kmeans | 0.589 (0.527-0.691) | 0.555 (0.482-0.634) | 0.528 (0.472-0.599) | 0.502 (0.449-0.568) |
| per_tumor_gmm | 0.593 (0.561-0.641) | 0.548 (0.528-0.567) | 0.532 (0.508-0.55) | 0.527 (0.514-0.541) |
| depth_shells | -0.0041 (-0.0527-0.0479) | -0.0971 (-0.134--0.0415) | -0.141 (-0.183--0.0939) | -0.164 (-0.218--0.122) |

## Davies-Bouldin (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.434 (0.287-0.552) | 0.492 (0.431-0.543) | 0.489 (0.451-0.518) | 0.479 (0.448-0.517) |
| cohort_multiotsu | 0.419 (0.312-0.55) | 0.485 (0.411-0.538) | 0.482 (0.44-0.516) | 0.493 (0.459-0.512) |
| cohort_kmeans | 0.418 (0.312-0.55) | 0.486 (0.407-0.54) | 0.488 (0.436-0.519) | 0.495 (0.459-0.513) |
| per_tumor_gmm | 0.567 (0.535-0.634) | 0.538 (0.521-0.559) | 0.534 (0.522-0.549) | 0.527 (0.513-0.541) |
| depth_shells | 4.42 (2.65-9.27) | 8.48 (4.52-17.3) | 13.2 (6.18-28.3) | 19.7 (10.1-41.1) |

## Calinski-Harabasz (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 665 (224-1.98e+03) | 1.46e+03 (643-2.17e+03) | 1.69e+03 (591-2.53e+03) | 1.83e+03 (680-2.79e+03) |
| cohort_multiotsu | 924 (276-1.77e+03) | 1.46e+03 (562-2.1e+03) | 1.77e+03 (505-2.66e+03) | 1.81e+03 (803-2.83e+03) |
| cohort_kmeans | 920 (276-1.78e+03) | 1.46e+03 (552-2.13e+03) | 1.74e+03 (506-2.87e+03) | 1.83e+03 (838-2.83e+03) |
| per_tumor_gmm | 1.97e+03 (491-3.51e+03) | 2.73e+03 (1.33e+03-4.34e+03) | 3.6e+03 (2.14e+03-4.83e+03) | 4.39e+03 (2.82e+03-6.23e+03) |
| depth_shells | 26.8 (5.67-101) | 24.8 (8.58-86.5) | 19.2 (8-63.5) | 17.9 (6.97-53.8) |

## Stability ARI (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.896 (0.778-0.989) | 0.833 (0.694-0.898) | 0.601 (0.515-0.8) | 0.793 (0.668-0.867) |
| cohort_multiotsu | 0.913 (0.859-0.976) | 0.901 (0.858-0.938) | 0.815 (0.764-0.874) | 0.857 (0.758-0.907) |
| cohort_kmeans | 0.91 (0.836-0.981) | 0.896 (0.848-0.934) | 0.784 (0.698-0.884) | 0.847 (0.791-0.906) |
| per_tumor_gmm | 1 (0.998-1) | 0.998 (0.992-1) | 0.993 (0.968-0.998) | 0.974 (0.916-0.994) |
| depth_shells | 1 (1-1) | 1 (1-1) | 1 (1-1) | 1 (1-1) |

## Empty-habitat rate

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.12 | 0.153 | 0.165 | 0.252 |
| cohort_multiotsu | 0.11 | 0.147 | 0.188 | 0.238 |
| cohort_kmeans | 0.11 | 0.15 | 0.19 | 0.24 |
| per_tumor_gmm | 0 | 0 | 0.00253 | 0 |
| depth_shells | 0 | 0.00333 | 0.0125 | 0.026 |

## Failed transforms

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 1 | 1 | 1 | 1 |
| cohort_multiotsu | 1 | 1 | 1 | 1 |
| cohort_kmeans | 1 | 1 | 1 | 1 |
| per_tumor_gmm | 1 | 1 | 2 | 3 |
| depth_shells | 1 | 1 | 1 | 1 |

## Pieces per habitat (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 4.75 (1.5-20.4) | 11.6 (4.88-26.2) | 15.8 (6.46-34.3) | 16.2 (7-34.7) |
| cohort_multiotsu | 5.5 (1.5-21.4) | 11.8 (4.88-26.8) | 16.5 (6.69-29.5) | 18.2 (6.44-37.6) |
| cohort_kmeans | 5.25 (1.5-21.5) | 12.5 (5-27.5) | 17 (6.62-28.6) | 17.6 (6.81-37.6) |
| per_tumor_gmm | 16.5 (7.5-35.1) | 21.8 (9.83-45.2) | 30.2 (13.6-62.5) | 36.5 (17.4-77.6) |
| depth_shells | 1.5 (1-3) | 2 (1.33-3.33) | 2.25 (1.5-5) | 3.33 (1.8-10.8) |

## Largest-piece share (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.896 (0.722-0.999) | 0.739 (0.64-0.85) | 0.698 (0.587-0.798) | 0.674 (0.589-0.799) |
| cohort_multiotsu | 0.868 (0.697-0.993) | 0.76 (0.669-0.859) | 0.731 (0.6-0.812) | 0.676 (0.581-0.789) |
| cohort_kmeans | 0.866 (0.697-0.993) | 0.757 (0.672-0.848) | 0.72 (0.599-0.817) | 0.687 (0.578-0.786) |
| per_tumor_gmm | 0.844 (0.685-0.945) | 0.736 (0.637-0.836) | 0.672 (0.582-0.757) | 0.604 (0.514-0.701) |
| depth_shells | 1 (0.991-1) | 0.995 (0.948-0.999) | 0.984 (0.902-0.998) | 0.961 (0.785-0.993) |

## BIC: share of folds/patients where this K is preferred (GMM only)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0 | 0.2 | 0.8 | n/a |
| cohort_multiotsu | n/a | n/a | n/a | n/a |
| cohort_kmeans | n/a | n/a | n/a | n/a |
| per_tumor_gmm | 0.455 | 0.283 | 0.263 | n/a |
| depth_shells | n/a | n/a | n/a | n/a |

## Patients with at least one empty habitat (%)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 24 | 39 | 44 | 73 |
| cohort_multiotsu | 22 | 38 | 53 | 68 |
| cohort_kmeans | 22 | 39 | 54 | 69 |
| per_tumor_gmm | 0 | 0 | 1.01 | 0 |
| depth_shells | 0 | 1 | 5 | 13 |

## Tiny-habitat rate

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.1 | 0.117 | 0.142 | 0.146 |
| cohort_multiotsu | 0.09 | 0.147 | 0.135 | 0.148 |
| cohort_kmeans | 0.09 | 0.14 | 0.135 | 0.144 |
| per_tumor_gmm | 0 | 0.00333 | 0.00758 | 0.0163 |
| depth_shells | 0 | 0.00333 | 0.01 | 0.016 |

## Stability protocol per method

- `cohort_gmm`: training_subset_stability
- `cohort_kmeans`: training_subset_stability
- `cohort_multiotsu`: training_subset_stability
- `depth_shells`: deterministic_check
- `per_tumor_gmm`: seed_stability
