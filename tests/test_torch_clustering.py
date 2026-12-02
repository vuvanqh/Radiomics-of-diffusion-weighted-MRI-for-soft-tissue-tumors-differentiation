import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from conftest import requires_cuda
from habitat_analysis.clustering.torch_clustering import (
    fit_gaussian_mixture,
    fit_kmeans,
    pad_batch,
    predict_gaussian_mixture,
    predict_kmeans,
)


def three_groups(seed=0, n_features=1):
    rng = np.random.default_rng(seed)
    centers = np.array([[600.0, 10.0], [1300.0, 30.0], [2200.0, 20.0]])[:, :n_features]
    spreads = np.array([[60.0, 3.0], [120.0, 5.0], [200.0, 4.0]])[:, :n_features]
    sizes = [3000, 2000, 1000]
    return np.concatenate([rng.normal(c, s, (n, n_features)) for c, s, n in zip(centers, spreads, sizes)])


def as_batch(x, device="cpu"):
    return pad_batch([x.astype(np.float32)], torch.device(device))


def test_gaussian_mixture_matches_scikit_learn():
    for n_features in (1, 2):
        x = three_groups(n_features=n_features)
        features, mask = as_batch(x)
        ours = fit_gaussian_mixture(features, mask, 3, n_init=3, reg_covar=1e-6, seed=0)
        reference = GaussianMixture(3, covariance_type="diag", reg_covar=1e-6, n_init=3, random_state=0).fit(x)
        order_ours = torch.argsort(ours.means[0, :, 0]).numpy()
        order_ref = np.argsort(reference.means_[:, 0])
        assert np.allclose(ours.means[0, order_ours].numpy(), reference.means_[order_ref], rtol=1e-3)
        assert np.allclose(ours.weights[0, order_ours].numpy(), reference.weights_[order_ref], atol=1e-3)
        assert np.allclose(ours.variances[0, order_ours].numpy(), reference.covariances_[order_ref], rtol=1e-2)
        assert abs(float(ours.bic()[0]) - reference.bic(x)) / abs(reference.bic(x)) < 1e-4
        labels = predict_gaussian_mixture(features, ours)[0].numpy()
        assert adjusted_rand_score(labels, reference.predict(x)) > 0.999


def test_kmeans_matches_scikit_learn():
    x = three_groups()
    features, mask = as_batch(x)
    ours = fit_kmeans(features, mask, 3, n_init=5, seed=0)
    reference = KMeans(3, n_init=5, random_state=0).fit(x)
    # Same optimum; the two implementations stop at slightly different points within the convergence tolerance.
    assert np.allclose(np.sort(ours.centers[0, :, 0].numpy()), np.sort(reference.cluster_centers_[:, 0]), rtol=1e-3)
    labels = predict_kmeans(features, ours.centers)[0].numpy()
    assert adjusted_rand_score(labels, reference.labels_) > 0.999


def test_padding_does_not_change_a_fit():
    x = three_groups()
    short = three_groups(seed=1)[:1500]
    alone = fit_gaussian_mixture(*as_batch(x), 3, n_init=2, seed=0)
    features, mask = pad_batch([x.astype(np.float32), short.astype(np.float32)], torch.device("cpu"))
    batched = fit_gaussian_mixture(features, mask, 3, n_init=2, seed=0)
    assert np.allclose(np.sort(alone.means[0, :, 0].numpy()), np.sort(batched.means[0, :, 0].numpy()), rtol=1e-4)


@requires_cuda
def test_cpu_and_cuda_give_the_same_partition():
    x = three_groups()
    cpu = fit_gaussian_mixture(*as_batch(x, "cpu"), 3, n_init=2, seed=0)
    gpu = fit_gaussian_mixture(*as_batch(x, "cuda"), 3, n_init=2, seed=0)
    assert np.allclose(cpu.means.numpy(), gpu.means.cpu().numpy(), rtol=1e-3)
    labels_cpu = predict_gaussian_mixture(as_batch(x, "cpu")[0], cpu)[0].numpy()
    labels_gpu = predict_gaussian_mixture(as_batch(x, "cuda")[0], gpu)[0].cpu().numpy()
    assert adjusted_rand_score(labels_cpu, labels_gpu) > 0.999
    k_cpu = fit_kmeans(*as_batch(x, "cpu"), 3, seed=0).centers.numpy()
    k_gpu = fit_kmeans(*as_batch(x, "cuda"), 3, seed=0).centers.cpu().numpy()
    assert np.allclose(np.sort(k_cpu[0, :, 0]), np.sort(k_gpu[0, :, 0]), rtol=1e-4)
