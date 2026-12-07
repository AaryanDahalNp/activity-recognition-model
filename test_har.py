"""Tests for har.py. Run with:  python -m pytest -q
They use small fake data, so they take a few seconds and need no downloads
(the last test uses the real UCI data if it is there).
"""
import numpy as np
import pandas as pd
import pytest
import torch

import har


def make_fake(n_subjects=12, per=40, n_classes=3, dataset_id=0, seed=0):
    """n_subjects people x n_classes activities x `per` windows each."""
    rng = np.random.RandomState(seed)
    X, y, sub, rec, r = [], [], [], [], 0
    for s in range(1, n_subjects + 1):
        for c in range(n_classes):
            X.append(rng.randn(per, 6, 128).astype(np.float32) + c + s * 0.1)
            y += [c] * per
            sub += [s] * per
            rec += [r] * per
            r += 1
    sub = np.array(sub)
    return dict(X=np.concatenate(X), y=np.array(y), subject=sub, group=dataset_id * 1000 + sub,
                recording=np.array(rec), dataset=np.full(len(y), dataset_id),
                class_names=har.GLOBAL_CLASSES[:n_classes], feats561=None)


@pytest.fixture
def fake():
    return make_fake()


def people(d, idx):
    return set(d["group"][idx])


# ---- splits (leakage) --------------------------------------------------------------
def test_p2_no_person_in_both_train_and_test(fake):
    for train, val, test in har.p2_subject(fake, seed=0):
        assert not people(fake, train) & people(fake, test)


def test_p2_is_leave_one_subject_out(fake):
    folds = har.p2_subject(fake, seed=0)
    assert len(folds) == len(np.unique(fake["group"]))
    assert all(len(people(fake, f[2])) == 1 for f in folds)


def test_validation_people_not_in_test_or_train(fake):
    for train, val, test in har.p2_subject(fake, seed=1):
        v = people(fake, val)
        assert v and not v & people(fake, test) and not v & people(fake, train)


def test_grouped_kfold_covers_each_person_once(fake):
    folds = har.p2_subject(fake, seed=0, n_folds=4)
    tested = [g for f in folds for g in people(fake, f[2])]
    assert sorted(tested) == sorted(np.unique(fake["group"]))
    for train, val, test in folds:
        assert not people(fake, train) & people(fake, test)


def test_p3_trains_on_source_tests_on_target():
    d = har.concat(make_fake(8, dataset_id=0), make_fake(6, dataset_id=1, seed=1))
    train, val, test = har.p3_cross(d, source_id=0, seed=0)[0]
    assert set(d["dataset"][train]) == {0} and set(d["dataset"][val]) == {0}
    assert set(d["dataset"][test]) == {1}
    assert not people(d, val) & people(d, train)


def test_p1_is_stratified_and_mixes_people(fake):
    train, val, test = har.p1_random(fake, seed=0)[0]
    assert not set(train) & set(test) and not set(val) & set(test)
    assert 0.18 < len(test) / len(fake["y"]) < 0.22
    # P1 SHOULD leak people across sides - that is exactly what the study measures
    assert people(fake, train) & people(fake, test)


# ---- normalization -------------------------------------------------------------------
def test_normalizer_uses_only_training_windows(fake):
    train = np.arange(0, 200)
    mean, std = har.fit_normalizer(fake["X"], train)
    np.testing.assert_allclose(mean, fake["X"][train].mean(axis=(0, 2)), rtol=1e-5)
    X2 = fake["X"].copy()
    X2[200:] += 1000.0                                    # change the non-training windows
    mean2, std2 = har.fit_normalizer(X2, train)
    np.testing.assert_array_equal(mean, mean2)
    np.testing.assert_array_equal(std, std2)
    assert not np.allclose(mean, fake["X"].mean(axis=(0, 2)))


# ---- windowing -----------------------------------------------------------------------
def test_window_count_and_overlap():
    sig = np.arange(128 + 64 * 3 + 10, dtype=float)[:, None].repeat(6, 1)
    w = har.make_windows(sig, 128, 64)
    assert w.shape == (4, 6, 128)                         # the 10 leftover samples are dropped
    np.testing.assert_array_equal(w[0, 0, 64:], w[1, 0, :64])
    assert len(har.make_windows(np.zeros((100, 6)), 128, 64)) == 0


def fake_motionsense(root):
    rng = np.random.RandomState(0)
    for folder, sub, n in [("wlk_7", 1, 400), ("wlk_7", 2, 300), ("sit_5", 1, 260), ("jog_9", 1, 200)]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        cols = {f"{k}.{a}": rng.randn(n) * 0.1 for k in ("userAcceleration", "rotationRate") for a in "xyz"}
        cols.update({"gravity.x": np.zeros(n), "gravity.y": np.zeros(n), "gravity.z": np.full(n, -1.0)})
        pd.DataFrame(cols).to_csv(root / folder / f"sub_{sub}.csv", index=False)


def test_motionsense_windows_never_span_two_recordings(tmp_path):
    fake_motionsense(tmp_path)
    d = har.load_motionsense(tmp_path)
    assert d["X"].shape[1:] == (6, 128)
    assert abs(d["X"][:, 2].mean() + 1.0) < 0.05          # total acc = user acc + gravity (about -1 on z)
    assert len(d["y"]) == sum((n - 128) // 64 + 1 for n in (400, 300, 260, 200))
    for r in np.unique(d["recording"]):                   # one person and one activity per recording
        m = d["recording"] == r
        assert len(np.unique(d["y"][m])) == 1 and len(np.unique(d["subject"][m])) == 1


def test_thin_nonoverlap_keeps_every_second_window(fake):
    thin = har.thin_nonoverlap(fake)
    for r in np.unique(thin["recording"]):
        n = (fake["recording"] == r).sum()
        assert (thin["recording"] == r).sum() == n // 2 + n % 2


# ---- rotation augmentation -----------------------------------------------------------
def test_rotation_keeps_vector_size_at_every_time_step():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(32, 6, 128)
    for R in (har.random_rotations(32, 180.0, g), har.fixed_angle_rotations(32, 90.0, g)):
        y = har.rotate_windows(x, R)
        assert torch.allclose(x[:, :3].norm(dim=1), y[:, :3].norm(dim=1), atol=1e-5)
        assert torch.allclose(x[:, 3:].norm(dim=1), y[:, 3:].norm(dim=1), atol=1e-5)


def test_rotations_are_proper_and_same_for_acc_and_gyro():
    R = har.random_rotations(16, 180.0, torch.Generator().manual_seed(1))
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(16, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(16), atol=1e-5)
    x = torch.randn(16, 3, 10)
    both = har.rotate_windows(torch.cat([x, x], 1), R)
    assert torch.allclose(both[:, :3], both[:, 3:], atol=1e-6)


def test_zero_angle_is_identity():
    x = torch.randn(4, 6, 128)
    R = har.fixed_angle_rotations(4, 0.0, torch.Generator().manual_seed(0))
    assert torch.allclose(har.rotate_windows(x, R), x, atol=1e-6)


# ---- labels and models -----------------------------------------------------------------
def test_label_mapping_matches_hand_written_table():
    assert har.UCI_LABELS == {1: "walking", 2: "upstairs", 3: "downstairs",
                              4: "sitting", 5: "standing", 6: "laying"}
    assert har.MOTIONSENSE_LABELS == {"wlk": "walking", "ups": "upstairs", "dws": "downstairs",
                                      "sit": "sitting", "std": "standing", "jog": "jogging"}
    assert har.SHARED5 == ["walking", "upstairs", "downstairs", "sitting", "standing"]
    assert set(har.UCI_LABELS.values()) & set(har.SHARED5) == set(har.SHARED5)
    assert set(har.MOTIONSENSE_LABELS.values()) & set(har.SHARED5) == set(har.SHARED5)


def test_select_classes_renumbers_in_the_order_given(fake):
    a = har.select_classes(fake, ["upstairs", "walking"])
    assert a["class_names"] == ["upstairs", "walking"] and set(a["y"]) == {0, 1}


def test_cnn_is_small_and_feature_vector_has_56_numbers(fake):
    model = har.CNN1D(6)
    assert har.count_params(model) < 100_000
    assert model(torch.randn(4, 6, 128)).shape == (4, 6)
    assert har.window_features(fake["X"][:5]).shape == (5, 56)


UCI = har.ROOT / "data/raw/uci_har"


@pytest.mark.skipif(not (UCI / "train").exists(), reason="UCI HAR raw data not downloaded")
def test_real_uci_has_30_people_and_chained_recordings():
    d = har.load_uci_har(UCI)
    assert d["X"].shape == (10299, 6, 128) and len(np.unique(d["subject"])) == 30
    assert 1.0 < np.linalg.norm(d["X"][d["y"] == 4][:, :3], axis=1).mean() < 1.1     # standing is about 1 g
    i = np.where(d["recording"][:-1] == d["recording"][1:])[0][:200]
    assert np.all(d["X"][i, :, 64:] == d["X"][i + 1, :, :64])                        # windows overlap by half
