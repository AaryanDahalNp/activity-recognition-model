"""Label mapping, the MotionSense loader (on fake CSVs), and the real UCI data if present."""
import numpy as np
import pandas as pd
import pytest
from har import datasets as D
from har.config import ROOT


def test_label_mapping_matches_hand_written_table():
    assert D.UCI_LABELS == {1: "walking", 2: "upstairs", 3: "downstairs",
                            4: "sitting", 5: "standing", 6: "laying"}
    assert D.MOTIONSENSE_LABELS == {"wlk": "walking", "ups": "upstairs", "dws": "downstairs",
                                    "sit": "sitting", "std": "standing", "jog": "jogging"}
    assert D.SHARED5 == ["walking", "upstairs", "downstairs", "sitting", "standing"]
    # The five shared classes must resolve to the same names from both datasets.
    uci = {n for n in D.UCI_LABELS.values()} & set(D.SHARED5)
    ms = {n for n in D.MOTIONSENSE_LABELS.values()} & set(D.SHARED5)
    assert uci == ms == set(D.SHARED5)


def test_restrict_classes_gives_same_ids_in_both_datasets(fake):
    a = fake.restrict_classes(["walking", "upstairs"])
    assert a.class_names == ["walking", "upstairs"] and set(a.y) <= {0, 1}


def _fake_motionsense(root, rng):
    for folder, sub, n in [("wlk_7", 1, 400), ("wlk_7", 2, 300), ("sit_5", 1, 260), ("jog_9", 1, 200)]:
        d = root / folder
        d.mkdir(parents=True, exist_ok=True)
        cols = {f"{k}.{a}": rng.randn(n) * 0.1 for k in ("userAcceleration", "rotationRate") for a in "xyz"}
        cols.update({"gravity.x": np.zeros(n), "gravity.y": np.zeros(n), "gravity.z": np.full(n, -1.0)})
        pd.DataFrame(cols).to_csv(d / f"sub_{sub}.csv", index=False)


def test_motionsense_loader_total_acc_and_recording_boundaries(tmp_path):
    _fake_motionsense(tmp_path, np.random.RandomState(0))
    ds = D.load_motionsense(tmp_path)
    assert ds.X.shape[1:] == (6, 128)
    # total acc = user acc + gravity: z channel averages about -1 g, not 0.
    assert abs(ds.X[:, 2].mean() + 1.0) < 0.05
    # each recording's windows count = floor((len-128)/64)+1; none spans a boundary
    expected = sum((n - 128) // 64 + 1 for n in (400, 300, 260, 200))
    assert len(ds) == expected
    assert len(np.unique(ds.recording)) == 4
    # windows of one recording are never shared with another: subject/label constant per recording
    for r in np.unique(ds.recording):
        m = ds.recording == r
        assert len(np.unique(ds.y[m])) == 1 and len(np.unique(ds.subject[m])) == 1


def test_thin_nonoverlapping_removes_all_overlap(fake):
    thin = D.thin_nonoverlapping(fake)
    assert len(thin) < len(fake)
    # kept windows are positions 0,2,4,... of each recording => at least 2 apart in time
    for r in np.unique(thin.recording):
        assert (thin.recording == r).sum() == (fake.recording == r).sum() // 2 + (fake.recording == r).sum() % 2


UCI = ROOT / "data/raw/uci_har"


@pytest.mark.skipif(not (UCI / "train").exists(), reason="UCI HAR raw data not present")
def test_real_uci_has_30_subjects_and_chained_recordings():
    ds = D.load_uci_har(UCI)
    assert ds.X.shape == (10299, 6, 128) and len(np.unique(ds.subject)) == 30
    assert 1.0 < np.linalg.norm(ds.X[ds.y == 4][:, :3], axis=1).mean() < 1.1     # standing ~ 1 g
    # inside one recording consecutive windows overlap by exactly half
    i = np.where(ds.recording[:-1] == ds.recording[1:])[0][:200]
    assert np.all(ds.X[i, :, 64:] == ds.X[i + 1, :, :64])
