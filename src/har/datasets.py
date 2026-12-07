"""Loaders that return every dataset in ONE common format (see HARData).

Nothing downstream (splits, models, evaluation) knows which dataset it is reading.
Common format: windows X [N, 6, 128] with channels
    [total_acc_x, total_acc_y, total_acc_z, gyro_x, gyro_y, gyro_z]
in units of g and rad/s, plus label, subject, recording and dataset id per window.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .windows import window_recordings

# ---- Label vocabulary -------------------------------------------------------------
# One global list of activity names. Each dataset maps its own labels into it.
# The first five are the classes both datasets share (used for cross-dataset runs).
GLOBAL_CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying", "jogging"]
SHARED5 = GLOBAL_CLASSES[:5]

# Hand-written tables (a test compares the code against these literal tables).
UCI_LABELS = {1: "walking", 2: "upstairs", 3: "downstairs", 4: "sitting", 5: "standing", 6: "laying"}
MOTIONSENSE_LABELS = {"wlk": "walking", "ups": "upstairs", "dws": "downstairs",
                      "sit": "sitting", "std": "standing", "jog": "jogging"}

UCI_ID, MOTIONSENSE_ID = 0, 1


@dataclass
class HARData:
    X: np.ndarray                 # [N, 6, 128] float32
    y: np.ndarray                 # [N] int, index into class_names
    subject: np.ndarray           # [N] int, subject number *within* its dataset
    recording: np.ndarray         # [N] int, unique recording id
    dataset: np.ndarray           # [N] int, UCI_ID or MOTIONSENSE_ID
    class_names: list = field(default_factory=lambda: list(GLOBAL_CLASSES))
    feats561: np.ndarray = None   # UCI's engineered features (UCI only; used by M2)

    def __len__(self):
        return len(self.y)

    @property
    def group(self):
        """Globally unique person id. Subject 3 of UCI and subject 3 of MotionSense are
        different people, so we fold the dataset id into the key."""
        return self.dataset * 1000 + self.subject

    def subset(self, idx):
        f = self.feats561[idx] if self.feats561 is not None else None
        return HARData(self.X[idx], self.y[idx], self.subject[idx], self.recording[idx],
                       self.dataset[idx], self.class_names, f)

    def restrict_classes(self, names):
        """Keep only windows of the given classes and relabel them 0..K-1 in the order given.
        Using the same `names` list for both datasets guarantees identical label ids."""
        old_ids = [self.class_names.index(n) for n in names]
        keep = np.isin(self.y, old_ids)
        remap = {o: i for i, o in enumerate(old_ids)}
        out = self.subset(np.where(keep)[0])
        out.y = np.array([remap[v] for v in out.y], dtype=np.int64)
        out.class_names = list(names)
        return out


def concat(a, b):
    """Stack two datasets (same class_names) into one; used for cross-dataset runs."""
    assert a.class_names == b.class_names
    f = None if a.feats561 is None or b.feats561 is None else np.concatenate([a.feats561, b.feats561])
    return HARData(np.concatenate([a.X, b.X]), np.concatenate([a.y, b.y]),
                   np.concatenate([a.subject, b.subject]), np.concatenate([a.recording, b.recording]),
                   np.concatenate([a.dataset, b.dataset]), a.class_names, f)


def thin_nonoverlapping(ds):
    """E1 control: keep every second window inside each recording so no two kept windows
    overlap (consecutive windows share 50%, windows i and i+2 share nothing)."""
    keep = np.zeros(len(ds), dtype=bool)
    # Windows of one recording are contiguous and in time order, so a running counter
    # that resets at each new recording gives each window its position in its recording.
    pos, prev = 0, None
    for i, r in enumerate(ds.recording):
        pos = pos + 1 if r == prev else 0
        prev = r
        keep[i] = pos % 2 == 0
    return ds.subset(np.where(keep)[0])


# ---- UCI HAR ------------------------------------------------------------------------
# Channel files in "Inertial Signals". We use *total* acceleration (body + gravity),
# in g, and the gyroscope in rad/s (confirmed from the dataset README).
UCI_CHANNELS = ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]


def load_uci_har(root):
    """Load the original UCI release (NOT the Kaggle 561-feature version). The provided
    train and test partitions are merged into one pool of 30 people; the study builds
    its own splits."""
    root = Path(root)
    Xs, ys, subs, f561 = [], [], [], []
    for part in ("train", "test"):
        sig = [np.loadtxt(root / part / "Inertial Signals" / f"{c}_{part}.txt") for c in UCI_CHANNELS]
        Xs.append(np.stack(sig, axis=1))                                   # [n, 6, 128]
        ys.append(np.loadtxt(root / part / f"y_{part}.txt").astype(int))
        subs.append(np.loadtxt(root / part / f"subject_{part}.txt").astype(int))
        f561.append(np.loadtxt(root / part / f"X_{part}.txt"))
    X = np.concatenate(Xs).astype(np.float32)
    y_raw, subject = np.concatenate(ys), np.concatenate(subs)

    # UCI does not publish recording ids, but its windows are in time order with 50%
    # overlap: the second half of window i equals the first half of window i+1. A new
    # recording ("bout") starts wherever that chain breaks or the person/activity changes.
    chained = np.all(X[:-1, :, 64:] == X[1:, :, :64], axis=(1, 2))
    new_rec = ~chained | (np.diff(y_raw) != 0) | (np.diff(subject) != 0)
    recording = np.concatenate([[0], np.cumsum(new_rec)])

    y = np.array([GLOBAL_CLASSES.index(UCI_LABELS[v]) for v in y_raw], dtype=np.int64)
    return HARData(X, y, subject, recording, np.full(len(y), UCI_ID), list(GLOBAL_CLASSES),
                   np.concatenate(f561).astype(np.float32))


# ---- MotionSense --------------------------------------------------------------------
def load_motionsense(root, window=128, step=64):
    """MotionSense 'A_DeviceMotion_data': folders like 'wlk_7/', files 'sub_12.csv'.
    Each file is one recording (one person, one trial). Total acceleration is
    userAcceleration + gravity (both already in g); gyro is rotationRate (rad/s).
    Axes are deliberately NOT aligned with UCI: that mismatch is part of the shift."""
    import pandas as pd
    root = Path(root)
    recs, rec_id = [], 0
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        code = folder.name.split("_")[0]
        if code not in MOTIONSENSE_LABELS:
            continue
        label = GLOBAL_CLASSES.index(MOTIONSENSE_LABELS[code])
        for f in sorted(folder.glob("sub_*.csv")):
            df = pd.read_csv(f)
            acc = df[["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]].values \
                + df[["gravity.x", "gravity.y", "gravity.z"]].values
            gyro = df[["rotationRate.x", "rotationRate.y", "rotationRate.z"]].values
            sig = np.concatenate([acc, gyro], axis=1)
            recs.append((sig, {"y": label, "subject": int(f.stem.split("_")[1]), "recording": rec_id}))
            rec_id += 1
    X, metas = window_recordings(recs, window, step)       # windowed per recording
    return HARData(X, np.array([m["y"] for m in metas], dtype=np.int64),
                   np.array([m["subject"] for m in metas]),
                   np.array([m["recording"] for m in metas]),
                   np.full(len(metas), MOTIONSENSE_ID), list(GLOBAL_CLASSES))


# ---- Cache --------------------------------------------------------------------------
def manifest(ds):
    counts = {n: int((ds.y == i).sum()) for i, n in enumerate(ds.class_names)}
    return {"n_windows": len(ds), "class_counts": counts, "n_subjects": int(len(np.unique(ds.group)))}


def load_dataset(name, cfg):
    """name in {'uci','motionsense'}. Builds from raw files on first call, then reads the
    single .npz cache (plus a small manifest .json beside it)."""
    cache = Path(cfg["paths"]["cache"]) / f"{name}.npz"
    if not cache.exists():
        raw = Path(cfg["paths"]["raw"])
        if name == "uci":
            ds = load_uci_har(raw / "uci_har")
        elif name == "motionsense":
            ds = load_motionsense(raw / "motionsense" / "A_DeviceMotion_data",
                                  cfg["data"]["window"], cfg["data"]["step"])
        else:
            raise ValueError(name)
        cache.parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(X=ds.X, y=ds.y, subject=ds.subject, recording=ds.recording, dataset=ds.dataset)
        if ds.feats561 is not None:
            arrays["feats561"] = ds.feats561
        np.savez_compressed(cache, **arrays)
        cache.with_suffix(".json").write_text(json.dumps(manifest(ds), indent=2))
    z = np.load(cache)
    return HARData(z["X"], z["y"], z["subject"], z["recording"], z["dataset"], list(GLOBAL_CLASSES),
                   z["feats561"] if "feats561" in z else None)
