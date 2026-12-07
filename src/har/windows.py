"""Cutting continuous recordings into fixed windows.

The one rule that matters: a window must never cross the boundary between two
recordings, otherwise it would splice together two unrelated signals. We guarantee
this by windowing each recording on its own and only then stacking the results.
"""
import numpy as np


def make_windows(signal, size=128, step=64):
    """signal: [T, C] array of ONE recording -> [n, C, size] windows (50% overlap by default).

    Leftover samples at the end that don't fill a window are dropped.
    """
    T = signal.shape[0]
    if T < size:
        return np.empty((0, signal.shape[1], size), dtype=np.float32)
    starts = np.arange(0, T - size + 1, step)
    # Fancy indexing builds all windows at once: [n, size, C] -> transpose to [n, C, size].
    idx = starts[:, None] + np.arange(size)[None, :]
    return signal[idx].transpose(0, 2, 1).astype(np.float32)


def window_recordings(recordings, size=128, step=64):
    """recordings: iterable of (signal [T, C], meta dict). Returns stacked windows and
    one meta dict per window. Windowing per recording is what prevents boundary crossing."""
    X, metas = [], []
    for signal, meta in recordings:
        w = make_windows(signal, size, step)
        X.append(w)
        metas.extend([meta] * len(w))
    return np.concatenate(X) if X else np.empty((0, 6, size), np.float32), metas
