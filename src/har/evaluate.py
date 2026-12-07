"""Metrics, calibration, abstention and the paired bootstrap over subjects."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def macro_f1(y_true, y_pred, labels=None):
    """Macro-F1 over `labels` (default: classes present in y_true, so a person who never
    does a class is not punished for it)."""
    labels = np.unique(y_true) if labels is None else labels
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_class_f1(y_true, y_pred, n_classes):
    return f1_score(y_true, y_pred, labels=range(n_classes), average=None, zero_division=0).tolist()


def pooled_confusion(y_true, y_pred, n_classes):
    return confusion_matrix(y_true, y_pred, labels=range(n_classes))


def subject_scores(y_true, y_pred, subjects):
    """Per-person metrics. These feed the person-to-person spread AND the paired bootstrap."""
    out = {}
    for s in np.unique(subjects):
        m = subjects == s
        out[int(s)] = {"macro_f1": macro_f1(y_true[m], y_pred[m]),
                       "accuracy": float(accuracy_score(y_true[m], y_pred[m])), "n": int(m.sum())}
    return out


def ece(conf, correct, n_bins=15):
    """Expected calibration error, equal-width bins: sum_b (n_b/N) * |acc_b - conf_b|.
    Also returns per-bin (confidence, accuracy, count) for the reliability diagram."""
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
    """Accuracy vs coverage: answer only when confidence >= t. Returns (coverage, accuracy)."""
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    cov, acc = [], []
    for t in np.quantile(conf, np.linspace(0, 0.98, n_points)):
        m = conf >= t
        cov.append(float(m.mean()))
        acc.append(float(correct[m].mean()))
    return cov, acc


def mean_scores(runs, key="macro_f1"):
    """Average each person's score across seeds (never pick the best seed)."""
    acc = {}
    for r in runs:
        for s, v in r["per_subject"].items():
            acc.setdefault(s, []).append(v[key])
    return {s: float(np.mean(v)) for s, v in acc.items()}


def bootstrap_ci(values, n_boot=10000, seed=0):
    """Mean and 95% CI of per-person scores, resampling PEOPLE (variation across people)."""
    v = np.asarray(list(values))
    rng = np.random.RandomState(seed)
    means = v[rng.randint(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """95% CI for mean(a - b) where a, b map person -> score. The SAME people are scored
    under both conditions, so we resample people and take the paired difference.
    Honesty rule: if the interval contains 0, report 'no difference detected'."""
    common = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in common])
    rng = np.random.RandomState(seed)
    means = d[rng.randint(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n_subjects": len(d),
            "detected": not (lo <= 0 <= hi)}


def seed_std(runs, key="macro_f1"):
    """Variation across seeds (kept separate from variation across people)."""
    if len(runs) < 2:
        return float("nan")
    return float(np.std([np.mean([v[key] for v in r["per_subject"].values()]) for r in runs], ddof=1))
