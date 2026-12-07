"""The three evaluation protocols. Each returns a list of Fold(train, val, test) index arrays.

Rules enforced here for every protocol:
  * validation data is drawn from TRAINING people only (never from test people);
  * test people are never touched until the final score.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Fold:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _pick_val_groups(train_groups, n_val, rng):
    """Choose `n_val` of the training people to hold out for early stopping."""
    train_groups = np.array(sorted(train_groups))
    n_val = min(n_val, max(len(train_groups) - 1, 0))
    return rng.choice(train_groups, size=n_val, replace=False)


def p1_random(ds, seed, test_frac=0.2, val_frac=0.1):
    """P1: shuffle ALL windows, stratified 80/20. Same people (and overlapping windows)
    land on both sides, so this is the inflated score. Validation = a slice of train."""
    rng = np.random.RandomState(seed)
    train, val, test = [], [], []
    for c in np.unique(ds.y):                      # stratify: split each class separately
        idx = rng.permutation(np.where(ds.y == c)[0])
        n_test = int(round(len(idx) * test_frac))
        n_val = int(round((len(idx) - n_test) * val_frac))
        test.append(idx[:n_test])
        val.append(idx[n_test:n_test + n_val])
        train.append(idx[n_test + n_val:])
    return [Fold(np.sort(np.concatenate(train)), np.sort(np.concatenate(val)), np.sort(np.concatenate(test)))]


def p2_subject(ds, seed, n_val_subjects=3, n_folds=None, max_folds=None):
    """P2: hold out whole people. n_folds=None -> leave-one-subject-out (every person is
    the test set once). n_folds=k -> grouped k-fold (the cheaper fallback). max_folds is
    only for quick smoke runs."""
    groups = np.unique(ds.group)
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
        vg = _pick_val_groups(rest, n_val_subjects, rng)
        is_test, is_val = np.isin(ds.group, tg), np.isin(ds.group, vg)
        folds.append(Fold(np.where(~is_test & ~is_val)[0], np.where(is_val)[0], np.where(is_test)[0]))
    return folds


def p3_cross(ds, source_id, seed, n_val_subjects=3):
    """P3: train on every window of dataset `source_id`, test on every window of the other
    dataset. `ds` is the two datasets concatenated. A few SOURCE people give validation."""
    is_src = ds.dataset == source_id
    rng = np.random.RandomState(seed * 10007 + source_id)
    vg = _pick_val_groups(np.unique(ds.group[is_src]), n_val_subjects, rng)
    is_val = np.isin(ds.group, vg)
    return [Fold(np.where(is_src & ~is_val)[0], np.where(is_val)[0], np.where(~is_src)[0])]


def make_folds(ds, protocol, seed, cfg, source_id=None):
    """Dispatch on protocol name. 'p1_nonoverlap' is P1 on a dataset the caller already thinned."""
    s = cfg["split"]
    if protocol in ("p1", "p1_nonoverlap"):
        return p1_random(ds, seed, s["p1_test_frac"], s["p1_val_frac"])
    if protocol == "p2":
        return p2_subject(ds, seed, s["n_val_subjects"], s["p2_folds"], s.get("max_folds"))
    if protocol == "p3":
        return p3_cross(ds, source_id, seed, s["n_val_subjects"])
    raise ValueError(protocol)
