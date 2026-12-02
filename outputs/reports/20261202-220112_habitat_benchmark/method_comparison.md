# Habitat method comparison

Runs: `20261202-220112_habitat_benchmark`

Median (interquartile range) over held-out patients where applicable. `n/a` = metric not defined or not applicable (see benchmark_results_reference.md).

## Silhouette (median over patients)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.592 (0.523-0.696) | 0.551 (0.474-0.633) | 0.524 (0.473-0.592) | 0.495 (0.452-0.564) |
| cohort_multiotsu | 0.587 (0.519-0.692) | 0.556 (0.488-0.629) | 0.527 (0.473-0.609) | 0.499 (0.452-0.567) |
| cohort_kmeans | 0.587 (0.517-0.691) | 0.555 (0.491-0.636) | 0.529 (0.476-0.608) | 0.499 (0.456-0.568) |
| per_tumor_gmm | 0.597 (0.562-0.647) | 0.55 (0.529-0.566) | 0.533 (0.507-0.548) | 0.529 (0.515-0.541) |
| depth_shells | -0.00059 (-0.0513-0.0535) | -0.0947 (-0.137--0.0451) | -0.139 (-0.185--0.0919) | -0.166 (-0.223--0.116) |

## Davies-Bouldin (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.433 (0.295-0.551) | 0.491 (0.418-0.54) | 0.475 (0.444-0.519) | 0.486 (0.452-0.515) |
| cohort_multiotsu | 0.417 (0.315-0.558) | 0.481 (0.409-0.54) | 0.485 (0.439-0.516) | 0.492 (0.462-0.514) |
| cohort_kmeans | 0.414 (0.313-0.552) | 0.482 (0.405-0.54) | 0.486 (0.436-0.514) | 0.491 (0.461-0.515) |
| per_tumor_gmm | 0.565 (0.531-0.614) | 0.539 (0.521-0.562) | 0.534 (0.521-0.547) | 0.527 (0.512-0.538) |
| depth_shells | 4.05 (2.57-7.97) | 8.58 (4.24-17.2) | 12.9 (6.09-27.5) | 19.5 (10.2-37.2) |

## Calinski-Harabasz (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 678 (225-2e+03) | 1.44e+03 (531-2.17e+03) | 1.67e+03 (539-2.64e+03) | 1.79e+03 (662-2.87e+03) |
| cohort_multiotsu | 942 (292-1.96e+03) | 1.43e+03 (524-2.11e+03) | 1.8e+03 (479-2.71e+03) | 1.92e+03 (711-2.86e+03) |
| cohort_kmeans | 942 (292-1.92e+03) | 1.42e+03 (525-2.13e+03) | 1.8e+03 (476-2.72e+03) | 1.9e+03 (724-2.83e+03) |
| per_tumor_gmm | 1.97e+03 (461-3.49e+03) | 2.75e+03 (1.33e+03-4.37e+03) | 3.53e+03 (2.16e+03-4.96e+03) | 4.42e+03 (2.87e+03-6e+03) |
| depth_shells | 24.3 (8.04-95.5) | 25.9 (8.29-66.6) | 19.4 (7.73-60.1) | 18.8 (6.91-47.8) |

## Stability ARI (median)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.902 (0.787-1) | 0.816 (0.687-0.89) | 0.66 (0.517-0.831) | 0.774 (0.612-0.861) |
| cohort_multiotsu | 0.912 (0.85-0.976) | 0.903 (0.852-0.94) | 0.824 (0.759-0.897) | 0.855 (0.805-0.909) |
| cohort_kmeans | 0.908 (0.851-0.986) | 0.897 (0.848-0.936) | 0.806 (0.756-0.87) | 0.858 (0.787-0.91) |
| per_tumor_gmm | 1 (0.998-1) | 0.997 (0.99-1) | 0.993 (0.965-0.998) | 0.975 (0.917-0.995) |
| depth_shells | 1 (1-1) | 1 (1-1) | 1 (1-1) | 1 (1-1) |

## Empty-habitat rate

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.124 | 0.152 | 0.163 | 0.255 |
| cohort_multiotsu | 0.114 | 0.149 | 0.186 | 0.24 |
| cohort_kmeans | 0.114 | 0.152 | 0.186 | 0.242 |
| per_tumor_gmm | 0 | 0 | 0.0025 | 0 |
| depth_shells | 0 | 0.0033 | 0.0149 | 0.0277 |

## Failed transforms

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0 | 0 | 0 | 0 |
| cohort_multiotsu | 0 | 0 | 0 | 0 |
| cohort_kmeans | 0 | 0 | 0 | 0 |
| per_tumor_gmm | 0 | 0 | 1 | 2 |
| depth_shells | 0 | 0 | 0 | 0 |

## BIC: share of folds/patients where this K is preferred (GMM only)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0 | 0.2 | 0.8 | n/a |
| cohort_multiotsu | n/a | n/a | n/a | n/a |
| cohort_kmeans | n/a | n/a | n/a | n/a |
| per_tumor_gmm | 0.47 | 0.28 | 0.25 | n/a |
| depth_shells | n/a | n/a | n/a | n/a |

## Patients with at least one empty habitat (%)

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 24.8 | 38.6 | 43.6 | 73.3 |
| cohort_multiotsu | 22.8 | 38.6 | 52.5 | 68.3 |
| cohort_kmeans | 22.8 | 39.6 | 53.5 | 69.3 |
| per_tumor_gmm | 0 | 0 | 1 | 0 |
| depth_shells | 0 | 0.99 | 5.94 | 13.9 |

## Tiny-habitat rate

| method | K=2 | K=3 | K=4 | K=5 (additional check) |
|---|---|---|---|---|
| cohort_gmm | 0.099 | 0.119 | 0.141 | 0.143 |
| cohort_multiotsu | 0.0891 | 0.145 | 0.136 | 0.145 |
| cohort_kmeans | 0.0891 | 0.142 | 0.139 | 0.147 |
| per_tumor_gmm | 0 | 0.0033 | 0.01 | 0.0202 |
| depth_shells | 0 | 0.0033 | 0.0099 | 0.0178 |

## Stability protocol per method

- `cohort_gmm`: training_subset_stability
- `cohort_kmeans`: training_subset_stability
- `cohort_multiotsu`: training_subset_stability
- `depth_shells`: deterministic_check
- `per_tumor_gmm`: seed_stability
