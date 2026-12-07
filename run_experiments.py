"""Run the experiments.   python run_experiments.py check|e1|e3|e4 [--quick] [--force]

check : look at the datasets (counts, ~1 g on standing windows, missing classes, one plot per class)
e1    : leakage gap - all models on UCI HAR under P1, P1 without overlap, and P2
e3    : new phone - P2 inside each dataset (reference) and P3 in both directions, 5 classes
e4    : rotation augmentation - P3 with the CNN with and without augmentation, plus an angle sweep
E2 needs no training: make_figures.py analyses the E1 P2 runs.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import har
from har import CONFIG, SHARED5, UCI_ID, MOTIONSENSE_ID

SIX = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]


def seeds_for(model):
    """The CNN uses every seed; the other models are deterministic so one is enough."""
    return CONFIG["seeds"] if model == "m3" else CONFIG["seeds"][:1]


def check():
    out = Path(CONFIG["figures_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name in ("uci", "motionsense"):
        try:
            d = har.load_dataset(name)
        except FileNotFoundError:
            print(f"[{name}] raw data not found - run download_data.py first")
            continue
        names = d["class_names"]
        print(f"\n=== {name}: {len(d['y'])} windows, {len(np.unique(d['group']))} people")
        print({n: int((d["y"] == i).sum()) for i, n in enumerate(names)})
        stand = d["X"][d["y"] == names.index("standing")]
        print("average acceleration size while standing: %.3f g (should be about 1)"
              % np.linalg.norm(stand[:, :3], axis=1).mean())
        present = [i for i in range(len(names)) if (d["y"] == i).any()]
        for g in np.unique(d["group"]):                      # does anyone miss a class?
            counts = [(d["y"][d["group"] == g] == i).sum() for i in present]
            if min(counts) == 0:
                print("  person", g % 1000, "is missing", [names[i] for i, c in zip(present, counts) if c == 0])
        fig, axes = plt.subplots(2, len(present), figsize=(2.6 * len(present), 4), sharex=True)
        for j, c in enumerate(present):                      # one window per class
            w = d["X"][np.where(d["y"] == c)[0][0]]
            axes[0, j].plot(w[:3].T, lw=.8)
            axes[1, j].plot(w[3:].T, lw=.8)
            axes[0, j].set_title(names[c], fontsize=9)
        axes[0, 0].set_ylabel("acc (g)")
        axes[1, 0].set_ylabel("gyro (rad/s)")
        fig.tight_layout()
        fig.savefig(out / f"sanity_{name}.png", dpi=120)
        plt.close(fig)


def e1(force):
    d = har.select_classes(har.load_dataset("uci"), SIX)
    thin = har.thin_nonoverlap(d)                            # control: no two windows overlap
    for protocol in ("p1", "p1_nonoverlap", "p2"):
        data = thin if protocol == "p1_nonoverlap" else d
        for model in ("m0", "m1", "m2", "m3"):
            for seed in seeds_for(model):
                print("E1", protocol, model, "seed", seed)
                har.run_protocol("e1", "uci6", data, protocol, model, seed, force=force)


def e3(force):
    uci = har.select_classes(har.load_dataset("uci"), SHARED5)
    ms = har.select_classes(har.load_dataset("motionsense"), SHARED5)
    both = har.concat(uci, ms)
    for model in ("m0", "m1", "m3"):
        for seed in seeds_for(model):
            # reference: P2 inside each dataset on the SAME five classes
            for tag, data in (("uci5", uci), ("ms5", ms)):
                print("E3 p2", tag, model, "seed", seed)
                har.run_protocol("e3", tag, data, "p2", model, seed, force=force)
            for tag, src in (("uci5->ms5", UCI_ID), ("ms5->uci5", MOTIONSENSE_ID)):
                print("E3 p3", tag, model, "seed", seed)
                har.run_protocol("e3", tag, both, "p3", model, seed, source_id=src, force=force)


def e4(force):
    uci = har.select_classes(har.load_dataset("uci"), SHARED5)
    ms = har.select_classes(har.load_dataset("motionsense"), SHARED5)
    both = har.concat(uci, ms)
    for aug in (False, True):
        for tag, src in (("uci5->ms5", UCI_ID), ("ms5->uci5", MOTIONSENSE_ID)):
            for seed in CONFIG["seeds"]:
                print("E4 p3", tag, "aug =", aug, "seed", seed)
                har.run_protocol("e4", tag, both, "p3", "m3", seed, source_id=src, aug=aug,
                                 test_angles=CONFIG["test_angles"], force=force)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["check", "e1", "e3", "e4"])
    ap.add_argument("--quick", action="store_true", help="tiny smoke run into results_quick/")
    ap.add_argument("--force", action="store_true", help="recompute runs that already exist")
    args = ap.parse_args()
    if args.quick:
        CONFIG.update(har.QUICK)
    if args.what == "check":
        check()
    else:
        {"e1": e1, "e3": e3, "e4": e4}[args.what](args.force)
