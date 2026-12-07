"""M1 hand-crafted features: 56 numbers per window (the spec asks for "about 60").

Per signal: mean, std, min, max, and spectral energy in three frequency bands (7 numbers).
Signals: the 6 raw channels + acceleration magnitude + rotation magnitude = 8 signals.
8 signals x 7 = 56 features. Magnitude is orientation-free, so it helps under device shift.
"""
import numpy as np


def window_features(X, bands_hz=((0, 2), (2, 5), (5, 25)), fs=50.0):
    """X: [N, 6, T] -> [N, 56]. No training statistics are used here, so computing this
    once for the whole dataset leaks nothing (scaling happens later, per fold)."""
    acc_mag = np.linalg.norm(X[:, :3], axis=1, keepdims=True)    # [N, 1, T]
    gyr_mag = np.linalg.norm(X[:, 3:], axis=1, keepdims=True)
    S = np.concatenate([X, acc_mag, gyr_mag], axis=1)            # [N, 8, T]

    T = S.shape[-1]
    power = np.abs(np.fft.rfft(S - S.mean(-1, keepdims=True), axis=-1)) ** 2 / T   # mean removed
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)

    feats = [S.mean(-1), S.std(-1), S.min(-1), S.max(-1)]
    for lo, hi in bands_hz:                                      # energy per band
        sel = (freqs >= lo) & (freqs < hi + 1e-9)
        feats.append(power[..., sel].sum(-1))
    return np.stack(feats, axis=-1).reshape(len(X), -1).astype(np.float32)


N_FEATURES = 8 * 7
