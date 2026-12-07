"""Tiny shared helpers for the run_e*.py scripts."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from har.config import load_config  # noqa: E402


def parse(name, extra=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke run into results_quick/")
    ap.add_argument("--force", action="store_true", help="recompute runs that already have a result file")
    if extra:
        extra(ap)
    args = ap.parse_args()
    return args, load_config(name, args.quick)


def seeds_for(model, cfg):
    """Neural models use every seed; logistic regression / majority are deterministic -> one."""
    return cfg["seeds"] if model == "m3" else cfg["seeds"][:1]
