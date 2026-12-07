"""Normalization statistics must come from training windows only."""
import numpy as np
from har.train import fit_normalizer


def test_stats_equal_train_stats_and_ignore_test_windows(fake):
    train = np.arange(0, 200)
    mean, std = fit_normalizer(fake.X, train)
    np.testing.assert_allclose(mean, fake.X[train].mean(axis=(0, 2)), rtol=1e-5)
    # Changing the non-training windows must not change the statistics.
    X2 = fake.X.copy()
    X2[200:] += 1000.0
    mean2, std2 = fit_normalizer(X2, train)
    np.testing.assert_array_equal(mean, mean2)
    np.testing.assert_array_equal(std, std2)


def test_stats_differ_from_whole_dataset_stats(fake):
    mean, _ = fit_normalizer(fake.X, np.arange(0, 120))
    assert not np.allclose(mean, fake.X.mean(axis=(0, 2)))
