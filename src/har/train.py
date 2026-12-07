"""Run one (dataset, protocol, model, seed) combination over all of its folds and save it.

Per fold: split -> (normalize with TRAIN stats only) -> fit -> predict test.
Everything that could leak (scaler, normalizer, early stopping) is fit inside the fold.
"""
import os
import time

import numpy as np
import torch

from .augment import fixed_angle_rotations, random_rotations, rotate_windows
from sklearn.metrics import accuracy_score

from .evaluate import ece, macro_f1, per_class_f1, subject_scores
from .features import window_features
from .models import CNN1D, build_sklearn
from .results import git_commit, run_name, save_run
from .splits import make_folds


def fit_normalizer(X, train_idx):
    """Per-channel mean/std from TRAINING windows only (over windows and time).
    Recomputed for every fold; test windows never influence it."""
    tr = X[train_idx]
    mean = tr.mean(axis=(0, 2)).astype(np.float32)
    std = (tr.std(axis=(0, 2)) + 1e-8).astype(np.float32)
    return mean, std


def _norm(x, mean, std):
    """z-score each channel; works for numpy-free torch tensors or numpy mean/std."""
    mean, std = torch.as_tensor(mean), torch.as_tensor(std)
    return (x - mean[None, :, None]) / std[None, :, None]


@torch.no_grad()
def _predict(model, X, mean, std, R=None, bs=1024):
    """Softmax probabilities. If R is given, rotate raw windows first, THEN normalize
    (rotation is physical, so it must happen in original units)."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        if R is not None:
            xb = rotate_windows(xb, R[i:i + bs])
        out.append(torch.softmax(model(_norm(xb, mean, std)), -1).numpy())
    return np.concatenate(out)


def fit_predict_cnn(ds, fold, cfg, seed, aug, test_angles):
    """Train M3 with Adam + early stopping on VALIDATION macro-F1 (patience 8), then
    predict the test fold with the best weights."""
    c = cfg["cnn"]
    n_classes = len(ds.class_names)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed)
    mean, std = fit_normalizer(ds.X, fold.train)
    mean_t, std_t = torch.from_numpy(mean), torch.from_numpy(std)   # tensors for the train loop
    Xtr, ytr = torch.from_numpy(ds.X[fold.train]), torch.from_numpy(ds.y[fold.train])

    model = CNN1D(n_classes, filters=c["filters"], kernel=c["kernel"], blocks=c["blocks"], dropout=c["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    lossf = torch.nn.CrossEntropyLoss()
    best_f1, best_state, bad, epochs = -1.0, None, 0, 0

    for epoch in range(c["max_epochs"]):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xtr)))
        for i in range(0, len(perm), c["batch_size"]):
            idx = perm[i:i + c["batch_size"]]
            xb = Xtr[idx]
            if aug:                                           # E4a: random rotation per window
                xb = rotate_windows(xb, random_rotations(len(xb), cfg["augment"]["max_angle_deg"], gen))
            loss = lossf(model(_norm(xb, mean_t, std_t)), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        epochs = epoch + 1
        # Early stopping uses validation people only (un-augmented, source domain).
        vf1 = macro_f1(ds.y[fold.val], _predict(model, ds.X[fold.val], mean, std).argmax(1),
                       labels=np.arange(n_classes))
        if vf1 > best_f1:
            best_f1, bad = vf1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best_state)

    Xte = ds.X[fold.test]
    probs = _predict(model, Xte, mean, std)
    sweep = {}
    for a in (test_angles or []):                             # fixed-angle rotated test sets
        R = fixed_angle_rotations(len(Xte), a, torch.Generator().manual_seed(seed * 1000 + int(a)))
        sweep[a] = _predict(model, Xte, mean, std, R)
    return probs, sweep, {"epochs": epochs, "best_val_f1": best_f1}


def fit_predict_sklearn(model_name, feats, ds, fold, cfg, seed):
    clf = build_sklearn(model_name, cfg, seed)
    clf.fit(feats[fold.train], ds.y[fold.train])
    probs = np.zeros((len(fold.test), len(ds.class_names)))
    probs[:, clf.classes_] = clf.predict_proba(feats[fold.test])   # classes missing in train get 0
    return probs, {}, {}


def run_protocol(exp, data_tag, ds, protocol, model_name, cfg, seed, source_id=None,
                 aug=False, test_angles=None, results_dir=None, force=False):
    """Run all folds of one protocol for one model/seed and write results/<name>.json."""
    meta = {"exp": exp, "data_tag": data_tag, "model": model_name, "protocol": protocol, "aug": aug}
    path = (results_dir or cfg["paths"]["results"]) + "/" + run_name(meta, seed)
    if os.path.exists(path) and not force:                    # resumable: skip finished runs
        print(f"  skip {os.path.basename(path)}")
        return path

    t0 = time.time()
    feats = None
    if model_name == "m0":
        feats = np.zeros((len(ds), 1))                        # majority class ignores its input
    elif model_name == "m1":
        feats = window_features(ds.X, [tuple(b) for b in cfg["features"]["bands_hz"]])
    elif model_name == "m2":
        assert ds.feats561 is not None, "M2 needs UCI's 561 features (UCI only)"
        feats = ds.feats561

    yt, yp, conf, subj, folds_info = [], [], [], [], []
    sweep_t = {}                                              # angle -> list of prob arrays
    for fold in make_folds(ds, protocol, seed, cfg, source_id):
        if model_name == "m3":
            probs, sweep, info = fit_predict_cnn(ds, fold, cfg, seed, aug, test_angles)
        else:
            probs, sweep, info = fit_predict_sklearn(model_name, feats, ds, fold, cfg, seed)
        yt.append(ds.y[fold.test]); yp.append(probs.argmax(1)); conf.append(probs.max(1))
        subj.append(ds.group[fold.test])
        for a, p in sweep.items():
            sweep_t.setdefault(a, []).append(p.argmax(1))
        folds_info.append({"test_groups": np.unique(ds.group[fold.test]).tolist(),
                           "val_groups": np.unique(ds.group[fold.val]).tolist(),
                           "n_train": int(len(fold.train)), "n_test": int(len(fold.test)), **info})

    yt, yp, conf, subj = map(np.concatenate, (yt, yp, conf, subj))
    n_classes = len(ds.class_names)
    correct = yt == yp
    e, _ = ece(conf, correct, cfg["eval"]["n_bins"])
    run = {
        "meta": meta, "seed": seed, "config": cfg, "git_commit": git_commit(),
        "class_names": ds.class_names, "seconds": round(time.time() - t0, 1), "folds": folds_info,
        "per_subject": subject_scores(yt, yp, subj),          # person -> macro-F1 / accuracy
        "metrics": {"macro_f1_pooled": macro_f1(yt, yp, np.arange(n_classes)),
                    "accuracy": float(accuracy_score(yt, yp)),
                    "per_class_f1": per_class_f1(yt, yp, n_classes), "ece": e},
        "predictions": {"y_true": yt.tolist(), "y_pred": yp.tolist(),
                        "confidence": np.round(conf, 4).tolist(), "subject": subj.tolist()},
    }
    if sweep_t:                                               # E4a: macro-F1 vs rotation angle
        run["angle_sweep"] = {str(a): {"macro_f1": macro_f1(yt, np.concatenate(v), np.arange(n_classes)),
                                       "per_subject": subject_scores(yt, np.concatenate(v), subj)}
                              for a, v in sweep_t.items()}
    out = save_run(results_dir or cfg["paths"]["results"], run)
    print(f"  done {out.name}  macro-F1={run['metrics']['macro_f1_pooled']:.3f}  ({run['seconds']}s)")
    return out
