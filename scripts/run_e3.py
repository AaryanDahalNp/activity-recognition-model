"""E3: new phone, new placement, on the five shared classes only.
Reference = P2 within each dataset; target = P3 in both directions (UCI->MS, MS->UCI)."""
from _common import parse, seeds_for
from har.datasets import MOTIONSENSE_ID, UCI_ID, concat, load_dataset
from har.train import run_protocol

args, cfg = parse("e3")
uci = load_dataset("uci", cfg).restrict_classes(cfg["classes"])
ms = load_dataset("motionsense", cfg).restrict_classes(cfg["classes"])
both = concat(uci, ms)

for model in cfg["models"]:
    for seed in seeds_for(model, cfg):
        # Reference: within-dataset P2 on the SAME five classes (never compare 5-class to 6-class).
        for tag, data in (("uci5", uci), ("ms5", ms)):
            print(f"E3 p2 {tag} {model} seed{seed}")
            run_protocol("e3", tag, data, "p2", model, cfg, seed, force=args.force)
        for tag, src in (("uci5->ms5", UCI_ID), ("ms5->uci5", MOTIONSENSE_ID)):
            print(f"E3 p3 {tag} {model} seed{seed}")
            run_protocol("e3", tag, both, "p3", model, cfg, seed, source_id=src, force=args.force)
