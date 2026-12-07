"""Windowing must never span two recordings."""
import numpy as np
from har.windows import make_windows, window_recordings


def test_window_count_and_overlap():
    sig = np.arange(128 + 64 * 3 + 10, dtype=float)[:, None].repeat(6, 1)
    w = make_windows(sig, 128, 64)
    assert w.shape == (4, 6, 128)                       # leftover 10 samples dropped
    np.testing.assert_array_equal(w[0, 0, 64:], w[1, 0, :64])   # 50% overlap


def test_no_window_spans_two_recordings():
    # Each recording is a constant equal to its id, so a window that mixed two
    # recordings would contain two different values.
    recs = [(np.full((n, 6), i, dtype=float), {"rec": i}) for i, n in enumerate([300, 200, 129, 500])]
    X, metas = window_recordings(recs, 128, 64)
    for w, m in zip(X, metas):
        assert np.all(w == m["rec"])


def test_short_recording_yields_no_windows():
    assert len(make_windows(np.zeros((100, 6)), 128, 64)) == 0
