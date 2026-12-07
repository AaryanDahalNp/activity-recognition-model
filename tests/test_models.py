"""Model sanity: the CNN stays under the 100k-parameter budget and features have the documented size."""
import torch
from har.features import N_FEATURES, window_features
from har.models import CNN1D, n_params


def test_cnn_is_small_and_outputs_class_logits():
    m = CNN1D(6)
    assert n_params(m) < 100_000
    assert m(torch.randn(4, 6, 128)).shape == (4, 6)


def test_feature_vector_size(fake):
    assert window_features(fake.X[:5]).shape == (5, N_FEATURES)
