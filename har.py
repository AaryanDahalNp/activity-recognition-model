"""
har.py - all the main code for the activity recognition generalization study.

Sections (in the order the data travels):
  1. settings
  2. loading the two datasets (UCI HAR and MotionSense) into one common format
  3. the three ways of splitting the data (P1, P2, P3)
  4. features for the simple model (M1)
  5. models (M0 majority, M1/M2 logistic regression, M3 1D CNN) and rotation augmentation
  6. training one run and saving it
  7. metrics (macro-F1, calibration, bootstrap)

Data format used everywhere: a dict `d` with
  d["X"]          windows, shape [N, 6, 128]  (acc x,y,z in g, gyro x,y,z in rad/s)
  d["y"]          activity number for each window
  d["subject"]    person number (inside its dataset)
  d["group"]      unique person id = dataset*1000 + subject (so UCI person 3 != MotionSense person 3)
  d["recording"]  which continuous recording the window came from
  d["dataset"]    0 = UCI HAR, 1 = MotionSense
  d["class_names"], d["feats561"] (UCI only)
"""
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# 1. Settings. These are fixed for the whole study (not tuned per experiment).
# ---------------------------------------------------------------------------
CONFIG = dict(
    quick=False,
    window=128, step=64,                 # 2.56 s windows, 50% overlap
    n_val_subjects=3,                    # training people held out for early stopping
    p1_test_frac=0.2, p1_val_frac=0.1,
    p2_folds=None,                       # None = leave-one-subject-out; a number = grouped k-fold
    max_folds=None,                      # only used by --quick
    seeds=[0, 1, 2],
    filters=64, kernel=5, blocks=3, dropout=0.3,
    lr=1e-3, batch_size=128, max_epochs=50, patience=8,
    C=1.0, max_iter=1000,                # logistic regression
    bands_hz=[[0, 2], [2, 5], [5, 25]],  # frequency bands for the M1 energy features
    max_angle_deg=180,                   # rotation augmentation
    n_bins=15, n_boot=10000,
    test_angles=[0, 30, 60, 90, 120, 150, 180],
    results_dir=str(ROOT / "results"),
    figures_dir=str(ROOT / "figures"),
)
# `--quick` makes a tiny smoke run that writes to separate folders (never report those numbers).
QUICK = dict(quick=True, seeds=[0], max_epochs=4, max_folds=3, n_boot=500,
             results_dir=str(ROOT / "results_quick"), figures_dir=str(ROOT / "figures_quick"))

# ---------------------------------------------------------------------------
# 2. Loading data
# ---------------------------------------------------------------------------
# One shared list of activity names; the first five exist in BOTH datasets.
GLOBAL_CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying", "jogging"]
SHARED5 = GLOBAL_CLASSES[:5]
UCI_LABELS = {1: "walking", 2: "upstairs", 3: "downstairs", 4: "sitting", 5: "standing", 6: "laying"}
MOTIONSENSE_LABELS = {"wlk": "walking", "ups": "upstairs", "dws": "downstairs",
                      "sit": "sitting", "std": "standing", "jog": "jogging"}
UCI_ID, MOTIONSENSE_ID = 0, 1
# UCI files we use: total acceleration (g) and gyroscope (rad/s)
UCI_CHANNELS = ["total_acc_x", "total_acc_y", "total_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]


def make_windows(signal, size=128, step=64):
    """Cut ONE recording [T, 6] into windows [n, 6, size]. Leftover samples are dropped."""
    if len(signal) < size:
        return np.empty((0, signal.shape[1], size), dtype=np.float32)
    starts = np.arange(0, len(signal) - size + 1, step)
    idx = starts[:, None] + np.arange(size)[None, :]
    return signal[idx].transpose(0, 2, 1).astype(np.float32)


def load_uci_har(root):
    """Load the ORIGINAL UCI release (raw 'Inertial Signals'), merging its train and test parts."""
    root = Path(root)
    X, y, subject, feats = [], [], [], []
    for part in ("train", "test"):
        sig = [np.loadtxt(root / part / "Inertial Signals" / f"{c}_{part}.txt") for c in UCI_CHANNELS]
        X.append(np.stack(sig, axis=1))
        y.append(np.loadtxt(root / part / f"y_{part}.txt").astype(int))
        subject.append(np.loadtxt(root / part / f"subject_{part}.txt").astype(int))
        feats.append(np.loadtxt(root / part / f"X_{part}.txt"))
    X = np.concatenate(X).astype(np.float32)
    y_raw, subject = np.concatenate(y), np.concatenate(subject)

    # UCI does not give recording ids. But the windows are in time order with 50% overlap, so the
    # second half of window i equals the first half of window i+1. When that chain breaks (or the
    # person / activity changes) a new recording has started.
    chained = np.all(X[:-1, :, 64:] == X[1:, :, :64], axis=(1, 2))
    new_rec = ~chained | (np.diff(y_raw) != 0) | (np.diff(subject) != 0)
    recording = np.concatenate([[0], np.cumsum(new_rec)])

    y = np.array([GLOBAL_CLASSES.index(UCI_LABELS[v]) for v in y_raw])
    return dict(X=X, y=y, subject=subject, recording=recording, dataset=np.full(len(y), UCI_ID),
                group=UCI_ID * 1000 + subject, class_names=list(GLOBAL_CLASSES),
                feats561=np.concatenate(feats).astype(np.float32))


def load_motionsense(root, window=128, step=64):
    """MotionSense: folders like 'wlk_7/' with files 'sub_12.csv'. One file = one recording.
    Total acceleration = userAcceleration + gravity. Axes are NOT aligned with UCI on purpose."""
    import pandas as pd
    root = Path(root)
    X, y, subject, recording = [], [], [], []
    rec_id = 0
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
            # window each recording on its own so a window never crosses two recordings
            w = make_windows(np.concatenate([acc, gyro], axis=1), window, step)
            X.append(w)
            y += [label] * len(w)
            subject += [int(f.stem.split("_")[1])] * len(w)
            recording += [rec_id] * len(w)
            rec_id += 1
    subject = np.array(subject)
    return dict(X=np.concatenate(X), y=np.array(y), subject=subject, recording=np.array(recording),
                dataset=np.full(len(y), MOTIONSENSE_ID), group=MOTIONSENSE_ID * 1000 + subject,
                class_names=list(GLOBAL_CLASSES), feats561=None)


def load_dataset(name):
    """name = 'uci' or 'motionsense'. Builds once from the raw files, then reads a .npz cache."""
    cache = ROOT / "data" / "cache" / f"{name}.npz"
    if not cache.exists():
        raw = ROOT / "data" / "raw"
        if name == "uci":
            d = load_uci_har(raw / "uci_har")
        else:
            d = load_motionsense(raw / "motionsense" / "A_DeviceMotion_data", CONFIG["window"], CONFIG["step"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in d.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(cache, **arrays)
        counts = {n: int((d["y"] == i).sum()) for i, n in enumerate(d["class_names"])}
        cache.with_suffix(".json").write_text(json.dumps(
            {"n_windows": len(d["y"]), "class_counts": counts, "n_subjects": len(np.unique(d["group"]))}, indent=2))
    z = np.load(cache)
    d = {k: z[k] for k in z.files}
    d["group"] = d["dataset"] * 1000 + d["subject"]
    d["class_names"] = list(GLOBAL_CLASSES)
    d.setdefault("feats561", None)
    return d


def subset(d, idx):
    """Keep only the windows in idx (arrays are indexed, other entries are copied as they are)."""
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def select_classes(d, names):
    """Keep only the given classes and renumber them 0..K-1 in the order given."""
    old = [d["class_names"].index(n) for n in names]
    out = subset(d, np.where(np.isin(d["y"], old))[0])
    out["y"] = np.array([old.index(v) for v in out["y"]])
    out["class_names"] = list(names)
    return out


def concat(a, b):
    """Stick two datasets together (used for the cross-dataset runs)."""
    out = {k: np.concatenate([a[k], b[k]]) for k in ("X", "y", "subject", "group", "recording", "dataset")}
    out["class_names"] = a["class_names"]
    out["feats561"] = None if a["feats561"] is None or b["feats561"] is None \
        else np.concatenate([a["feats561"], b["feats561"]])
    return out


def thin_nonoverlap(d):
    """E1 control: keep every second window of each recording so no two kept windows overlap."""
    keep = np.zeros(len(d["y"]), dtype=bool)
    pos, prev = 0, None
    for i, r in enumerate(d["recording"]):
        pos = pos + 1 if r == prev else 0       # position of this window inside its recording
        prev = r
        keep[i] = pos % 2 == 0
    return subset(d, np.where(keep)[0])


# ---------------------------------------------------------------------------
# 3. Splits. Each function returns a list of (train, val, test) index arrays.
#    Rules: validation people come from training people only; test people are untouched.
# ---------------------------------------------------------------------------
def pick_val_groups(train_groups, rng):
    train_groups = np.array(sorted(train_groups))
    n = min(CONFIG["n_val_subjects"], max(len(train_groups) - 1, 0))
    return rng.choice(train_groups, size=n, replace=False)


def p1_random(d, seed):
    """P1: shuffle all windows, stratified 80/20. Same people end up on both sides (the leak)."""
    rng = np.random.RandomState(seed)
    train, val, test = [], [], []
    for c in np.unique(d["y"]):                     # split each class separately (stratified)
        idx = rng.permutation(np.where(d["y"] == c)[0])
        n_test = int(round(len(idx) * CONFIG["p1_test_frac"]))
        n_val = int(round((len(idx) - n_test) * CONFIG["p1_val_frac"]))
        test.append(idx[:n_test])
        val.append(idx[n_test:n_test + n_val])
        train.append(idx[n_test + n_val:])
    return [(np.sort(np.concatenate(train)), np.sort(np.concatenate(val)), np.sort(np.concatenate(test)))]


def p2_subject(d, seed, n_folds=None, max_folds=None):
    """P2: hold out whole people. n_folds=None -> leave-one-subject-out; k -> grouped k-fold."""
    groups = np.unique(d["group"])
    if n_folds is None:
        test_sets = [[g] for g in groups]
    else:
        shuffled = np.random.RandomState(seed).permutation(groups)
        test_sets = [list(c) for c in np.array_split(shuffled, n_folds)]
    if max_folds:
        test_sets = test_sets[:max_folds]
    folds = []
    for tg in test_sets:
        rng = np.random.RandomState(seed * 10007 + int(tg[0]))
        rest = [g for g in groups if g not in tg]
        vg = pick_val_groups(rest, rng)
        is_test, is_val = np.isin(d["group"], tg), np.isin(d["group"], vg)
        folds.append((np.where(~is_test & ~is_val)[0], np.where(is_val)[0], np.where(is_test)[0]))
    return folds


def p3_cross(d, source_id, seed):
    """P3: train on the whole source dataset, test on the whole other dataset.
    d is both datasets stuck together. A few SOURCE people are kept for validation."""
    is_src = d["dataset"] == source_id
    rng = np.random.RandomState(seed * 10007 + source_id)
    vg = pick_val_groups(np.unique(d["group"][is_src]), rng)
    is_val = np.isin(d["group"], vg)
    return [(np.where(is_src & ~is_val)[0], np.where(is_val)[0], np.where(~is_src)[0])]


def make_folds(d, protocol, seed, source_id=None):
    if protocol in ("p1", "p1_nonoverlap"):      # p1_nonoverlap = P1 on data already thinned
        return p1_random(d, seed)
    if protocol == "p2":
        return p2_subject(d, seed, CONFIG["p2_folds"], CONFIG["max_folds"])
    if protocol == "p3":
        return p3_cross(d, source_id, seed)
    raise ValueError(protocol)


# ---------------------------------------------------------------------------
# 4. Features for M1: 8 signals x 7 numbers = 56 per window
# ---------------------------------------------------------------------------
def window_features(X, bands_hz=((0, 2), (2, 5), (5, 25)), fs=50.0):
    """Signals: 6 channels + acceleration size + rotation size. For each: mean, std, min, max,
    and spectral energy in three frequency bands. Uses nothing from the training set."""
    acc_mag = np.linalg.norm(X[:, :3], axis=1, keepdims=True)
    gyr_mag = np.linalg.norm(X[:, 3:], axis=1, keepdims=True)
    S = np.concatenate([X, acc_mag, gyr_mag], axis=1)                  # [N, 8, T]
    T = S.shape[-1]
    power = np.abs(np.fft.rfft(S - S.mean(-1, keepdims=True), axis=-1)) ** 2 / T
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    feats = [S.mean(-1), S.std(-1), S.min(-1), S.max(-1)]
    for lo, hi in bands_hz:
        sel = (freqs >= lo) & (freqs < hi + 1e-9)
        feats.append(power[..., sel].sum(-1))
    return np.stack(feats, axis=-1).reshape(len(X), -1).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Models and rotation augmentation
# ---------------------------------------------------------------------------
class CNN1D(nn.Module):
    """3 x [Conv1d(kernel 5, 64 filters) -> BatchNorm -> ReLU -> MaxPool] -> average over time
    -> Dropout(0.3) -> Linear. About 44k parameters."""

    def __init__(self, n_classes, filters=64, kernel=5, blocks=3, dropout=0.3):
        super().__init__()
        layers, c = [], 6
        for _ in range(blocks):
            layers += [nn.Conv1d(c, filters, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(filters), nn.ReLU(), nn.MaxPool1d(2)]
            c = filters
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(filters, n_classes))

    def forward(self, x):                              # x: [batch, 6, 128]
        return self.head(self.features(x).mean(dim=-1))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def rodrigues(axis, angle):
    """Rotation matrices [n,3,3] from unit axes [n,3] and angles [n] in radians."""
    zero = torch.zeros_like(angle)
    x, y, z = axis.unbind(-1)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)
    I = torch.eye(3).expand(len(angle), 3, 3)
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    return I + s * K + (1 - c) * (K @ K)


def random_axes(n, generator):
    a = torch.randn(n, 3, generator=generator)
    return a / a.norm(dim=-1, keepdim=True)


def random_rotations(n, max_angle_deg, generator):
    """Training augmentation: random axis, random angle between 0 and max_angle."""
    angle = torch.rand(n, generator=generator) * float(np.radians(max_angle_deg))
    return rodrigues(random_axes(n, generator), angle)


def fixed_angle_rotations(n, angle_deg, generator):
    """Test-time sweep: random axis but a fixed angle."""
    return rodrigues(random_axes(n, generator), torch.full((n,), float(np.radians(angle_deg))))


def rotate_windows(x, R):
    """x [B,6,T], R [B,3,3]. The SAME rotation is used for the acceleration and gyro triads."""
    acc = torch.einsum("bij,bjt->bit", R, x[:, :3])
    gyr = torch.einsum("bij,bjt->bit", R, x[:, 3:])
    return torch.cat([acc, gyr], dim=1)


# ---------------------------------------------------------------------------
# 6. Training and running one experiment setting
# ---------------------------------------------------------------------------
def fit_normalizer(X, train_idx):
    """Per-channel mean/std from TRAINING windows only (recomputed for every fold)."""
    tr = X[train_idx]
    return tr.mean(axis=(0, 2)).astype(np.float32), (tr.std(axis=(0, 2)) + 1e-8).astype(np.float32)


def normalize(x, mean, std):
    mean, std = torch.as_tensor(mean), torch.as_tensor(std)
    return (x - mean[None, :, None]) / std[None, :, None]


@torch.no_grad()
def predict_probs(model, X, mean, std, R=None):
    """Softmax probabilities. If R is given, rotate the raw windows first, then normalize."""
    model.eval()
    out = []
    for i in range(0, len(X), 1024):
        xb = torch.from_numpy(X[i:i + 1024])
        if R is not None:
            xb = rotate_windows(xb, R[i:i + 1024])
        out.append(torch.softmax(model(normalize(xb, mean, std)), -1).numpy())
    return np.concatenate(out)


def fit_predict_cnn(d, fold, seed, aug, test_angles):
    """Train M3 on the fold's training windows; stop early on validation macro-F1."""
    train, val, test = fold
    n_classes = len(d["class_names"])
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed)
    mean, std = fit_normalizer(d["X"], train)
    Xtr, ytr = torch.from_numpy(d["X"][train]), torch.from_numpy(d["y"][train])

    model = CNN1D(n_classes, CONFIG["filters"], CONFIG["kernel"], CONFIG["blocks"], CONFIG["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    loss_fn = nn.CrossEntropyLoss()
    best_f1, best_state, bad, epochs = -1.0, None, 0, 0

    for epoch in range(CONFIG["max_epochs"]):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xtr)))
        for i in range(0, len(perm), CONFIG["batch_size"]):
            idx = perm[i:i + CONFIG["batch_size"]]
            xb = Xtr[idx]
            if aug:                                       # E4a: random 3D rotation of each window
                xb = rotate_windows(xb, random_rotations(len(xb), CONFIG["max_angle_deg"], gen))
            loss = loss_fn(model(normalize(xb, mean, std)), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        epochs = epoch + 1
        # early stopping looks at the validation PEOPLE only
        val_pred = predict_probs(model, d["X"][val], mean, std).argmax(1)
        val_f1 = macro_f1(d["y"][val], val_pred, np.arange(n_classes))
        if val_f1 > best_f1:
            best_f1, bad = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CONFIG["patience"]:
                break
    model.load_state_dict(best_state)

    Xte = d["X"][test]
    probs = predict_probs(model, Xte, mean, std)
    sweep = {}
    for a in (test_angles or []):                         # test windows rotated by a fixed angle
        R = fixed_angle_rotations(len(Xte), a, torch.Generator().manual_seed(seed * 1000 + int(a)))
        sweep[a] = predict_probs(model, Xte, mean, std, R)
    return probs, sweep, {"epochs": epochs, "best_val_f1": best_f1}


def fit_predict_sklearn(model_name, feats, d, fold, seed):
    """M0 (majority class), M1 and M2 (logistic regression; scaler is fit on train rows only)."""
    train, _, test = fold
    if model_name == "m0":
        clf = DummyClassifier(strategy="prior")
    else:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=CONFIG["C"], max_iter=CONFIG["max_iter"], random_state=seed))
    clf.fit(feats[train], d["y"][train])
    probs = np.zeros((len(test), len(d["class_names"])))
    probs[:, clf.classes_] = clf.predict_proba(feats[test])
    return probs, {}, {}


def run_name(meta, seed):
    aug = "__aug" if meta.get("aug") else ""
    tag = meta["data_tag"].replace("->", "_to_")          # '>' is not allowed in Windows filenames
    return f"{meta['exp']}__{tag}__{meta['model']}__{meta['protocol']}{aug}__seed{seed}.json"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


def run_protocol(exp, data_tag, d, protocol, model_name, seed, source_id=None, aug=False,
                 test_angles=None, force=False):
    """Run every fold of one protocol for one model and seed, and save results/<name>.json."""
    meta = {"exp": exp, "data_tag": data_tag, "model": model_name, "protocol": protocol, "aug": aug}
    path = Path(CONFIG["results_dir"]) / run_name(meta, seed)
    if path.exists() and not force:                       # finished runs are skipped, so reruns resume
        print("  skip", path.name)
        return
    t0 = time.time()
    n_classes = len(d["class_names"])

    if model_name == "m0":
        feats = np.zeros((len(d["y"]), 1))                # majority class ignores its input
    elif model_name == "m1":
        feats = window_features(d["X"], [tuple(b) for b in CONFIG["bands_hz"]])
    elif model_name == "m2":
        feats = d["feats561"]
        assert feats is not None, "M2 needs UCI's 561 features (UCI only)"

    y_true, y_pred, conf, who, folds_info = [], [], [], [], []
    sweep_pred = {}                                       # angle -> predictions over all folds
    for fold in make_folds(d, protocol, seed, source_id):
        train, val, test = fold
        if model_name == "m3":
            probs, sweep, info = fit_predict_cnn(d, fold, seed, aug, test_angles)
        else:
            probs, sweep, info = fit_predict_sklearn(model_name, feats, d, fold, seed)
        y_true.append(d["y"][test])
        y_pred.append(probs.argmax(1))
        conf.append(probs.max(1))
        who.append(d["group"][test])
        for a, p in sweep.items():
            sweep_pred.setdefault(a, []).append(p.argmax(1))
        folds_info.append({"test_groups": np.unique(d["group"][test]).tolist(),
                           "val_groups": np.unique(d["group"][val]).tolist(),
                           "n_train": int(len(train)), "n_test": int(len(test)), **info})

    y_true, y_pred, conf, who = map(np.concatenate, (y_true, y_pred, conf, who))
    e, _ = ece(conf, y_true == y_pred, CONFIG["n_bins"])
    run = {
        "meta": meta, "seed": seed, "config": CONFIG, "git_commit": git_commit(),
        "class_names": d["class_names"], "seconds": round(time.time() - t0, 1), "folds": folds_info,
        "per_subject": subject_scores(y_true, y_pred, who),
        "metrics": {"macro_f1_pooled": macro_f1(y_true, y_pred, np.arange(n_classes)),
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "per_class_f1": f1_score(y_true, y_pred, labels=range(n_classes), average=None,
                                             zero_division=0).tolist(),
                    "ece": e},
        "predictions": {"y_true": y_true.tolist(), "y_pred": y_pred.tolist(),
                        "confidence": np.round(conf, 4).tolist(), "subject": who.tolist()},
    }
    if sweep_pred:                                        # E4a: score at every test rotation angle
        run["angle_sweep"] = {}
        for a, parts in sweep_pred.items():
            p = np.concatenate(parts)
            run["angle_sweep"][str(a)] = {"macro_f1": macro_f1(y_true, p, np.arange(n_classes)),
                                          "per_subject": subject_scores(y_true, p, who)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run))
    print(f"  done {path.name}  macro-F1={run['metrics']['macro_f1_pooled']:.3f}  ({run['seconds']}s)")


def load_runs(**filters):
    """Load every saved run whose meta matches the filters (used by make_figures.py)."""
    runs = []
    for p in sorted(Path(CONFIG["results_dir"]).glob("*.json")):
        r = json.loads(p.read_text())
        if all(r["meta"].get(k) == v for k, v in filters.items()):
            runs.append(r)
    return runs


# ---------------------------------------------------------------------------
# 7. Metrics
# ---------------------------------------------------------------------------
def macro_f1(y_true, y_pred, labels=None):
    """Macro-F1 over the classes present in y_true (so a person is not punished for a class
    they never did), unless labels are given."""
    labels = np.unique(y_true) if labels is None else labels
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def subject_scores(y_true, y_pred, subjects):
    """Score each person separately."""
    out = {}
    for s in np.unique(subjects):
        m = subjects == s
        out[int(s)] = {"macro_f1": macro_f1(y_true[m], y_pred[m]),
                       "accuracy": float(accuracy_score(y_true[m], y_pred[m])), "n": int(m.sum())}
    return out


def ece(conf, correct, n_bins=15):
    """Expected calibration error with equal-width bins. Also returns the bins for plotting."""
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_id = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    total, bins = 0.0, []
    for b in range(n_bins):
        m = bin_id == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
            bins.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return float(total), bins


def abstention_curve(conf, correct, n_points=50):
    """Answer only when confidence >= t. Returns coverage and accuracy for many thresholds."""
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    cov, acc = [], []
    for t in np.quantile(conf, np.linspace(0, 0.98, n_points)):
        m = conf >= t
        cov.append(float(m.mean()))
        acc.append(float(correct[m].mean()))
    return cov, acc


def mean_scores(runs, key="macro_f1"):
    """Each person's score averaged over seeds (never the best seed)."""
    acc = {}
    for r in runs:
        for s, v in r["per_subject"].items():
            acc.setdefault(s, []).append(v[key])
    return {s: float(np.mean(v)) for s, v in acc.items()}


def bootstrap_ci(values, n_boot=10000, seed=0):
    """Mean and 95% interval, resampling PEOPLE."""
    v = np.asarray(list(values))
    rng = np.random.RandomState(seed)
    means = v[rng.randint(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """95% interval for mean(a - b); a and b map person -> score for the SAME people.
    If the interval contains 0 we say 'no difference detected'."""
    common = sorted(set(a) & set(b))
    diff = np.array([a[s] - b[s] for s in common])
    rng = np.random.RandomState(seed)
    means = diff[rng.randint(0, len(diff), (n_boot, len(diff)))].mean(1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {"diff": float(diff.mean()), "lo": lo, "hi": hi, "n_subjects": len(diff),
            "detected": not (lo <= 0 <= hi)}


def seed_std(runs):
    """How much the score changes between seeds (kept separate from variation between people)."""
    if len(runs) < 2:
        return float("nan")
    return float(np.std([np.mean([v["macro_f1"] for v in r["per_subject"].values()]) for r in runs], ddof=1))
