"""Sanity checks on the cached datasets: manifest, class counts per person, ~1 g on standing
windows, and one plotted window per class."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from _common import parse
from har.datasets import load_dataset, manifest

_, cfg = parse("e1")
out = Path(cfg["paths"]["figures"]); out.mkdir(parents=True, exist_ok=True)

for name in ("uci", "motionsense"):
    try:
        ds = load_dataset(name, cfg)
    except FileNotFoundError:
        print(f"[{name}] raw data not found - run `make data` (see data/download.py)")
        continue
    print(f"\n=== {name} ===\n{manifest(ds)}")

    # Acceleration magnitude should be ~1 g when the phone is still (standing).
    stand = ds.X[ds.y == ds.class_names.index("standing")]
    mag = np.linalg.norm(stand[:, :3], axis=1).mean()
    print(f"mean |acc| on standing windows: {mag:.3f} g (expect ~1.0)")

    # Class counts per person; flag anyone missing a class that the dataset has.
    present = [i for i in range(len(ds.class_names)) if (ds.y == i).any()]
    for g in np.unique(ds.group):
        counts = [(ds.y[ds.group == g] == i).sum() for i in present]
        if min(counts) == 0:
            miss = [ds.class_names[i] for i, c in zip(present, counts) if c == 0]
            print(f"  subject {g % 1000} is missing: {miss}")

    # One window per class, acceleration (top) and gyro (bottom).
    fig, axes = plt.subplots(2, len(present), figsize=(2.6 * len(present), 4), sharex=True)
    for j, c in enumerate(present):
        w = ds.X[np.where(ds.y == c)[0][0]]
        for ch, lab in zip(w[:3], "xyz"): axes[0, j].plot(ch, lw=.8, label=lab)
        for ch, lab in zip(w[3:], "xyz"): axes[1, j].plot(ch, lw=.8, label=lab)
        axes[0, j].set_title(ds.class_names[c], fontsize=9)
    axes[0, 0].set_ylabel("total acc (g)"); axes[1, 0].set_ylabel("gyro (rad/s)")
    fig.tight_layout(); fig.savefig(out / f"sanity_{name}.png", dpi=120); plt.close(fig)
