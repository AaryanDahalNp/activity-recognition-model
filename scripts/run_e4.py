"""E4a: rotation augmentation. Rerun P3 (M3, both directions) with and without random 3D
rotation during training, and score each model on test windows rotated by fixed angles."""
from _common import parse
from har.datasets import MOTIONSENSE_ID, UCI_ID, concat, load_dataset
from har.train import run_protocol

args, cfg = parse("e4")
uci = load_dataset("uci", cfg).restrict_classes(cfg["classes"])
ms = load_dataset("motionsense", cfg).restrict_classes(cfg["classes"])
both = concat(uci, ms)

for aug in (False, True):
    for tag, src in (("uci5->ms5", UCI_ID), ("ms5->uci5", MOTIONSENSE_ID)):
        for seed in cfg["seeds"]:
            print(f"E4 p3 {tag} aug={aug} seed{seed}")
            run_protocol("e4", tag, both, "p3", cfg["model"], cfg, seed, source_id=src, aug=aug,
                         test_angles=cfg["eval"]["test_angles"], force=args.force)
