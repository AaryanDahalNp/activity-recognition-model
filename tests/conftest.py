"""Shared fixtures: a small synthetic dataset with the same structure as the real ones,
so the leakage/correctness tests run in seconds without any downloaded data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from har.datasets import GLOBAL_CLASSES, HARData  # noqa: E402


def make_fake(n_subjects=12, per=40, n_classes=3, dataset_id=0, seed=0):
    """n_subjects people x n_classes activities x `per` windows each."""
    rng = np.random.RandomState(seed)
    X, y, sub, rec = [], [], [], []
    r = 0
    for s in range(1, n_subjects + 1):
        for c in range(n_classes):
            X.append(rng.randn(per, 6, 128).astype(np.float32) + c + s * 0.1)
            y += [c] * per; sub += [s] * per; rec += [r] * per; r += 1
    X = np.concatenate(X)
    return HARData(X, np.array(y), np.array(sub), np.array(rec),
                   np.full(len(y), dataset_id), GLOBAL_CLASSES[:n_classes])


@pytest.fixture
def fake():
    return make_fake()
