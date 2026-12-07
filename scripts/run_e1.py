"""E1: leakage gap. M0-M3 on UCI HAR (six classes) under P1, P1 with non-overlapping
windows (control), and P2 (leave-one-subject-out)."""
from _common import parse, seeds_for
from har.datasets import load_dataset, thin_nonoverlapping
from har.train import run_protocol

args, cfg = parse("e1")
ds = load_dataset("uci", cfg).restrict_classes(cfg["classes"])
thin = thin_nonoverlapping(ds)          # control: no two windows overlap

for protocol in cfg["protocols"]:
    data = thin if protocol == "p1_nonoverlap" else ds
    for model in cfg["models"]:
        for seed in seeds_for(model, cfg):
            print(f"E1 {protocol} {model} seed{seed}")
            run_protocol("e1", cfg["data_tag"], data, protocol, model, cfg, seed, force=args.force)
