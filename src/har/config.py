"""Config loading: configs/base.yaml (frozen hyperparameters) merged with one experiment YAML."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]   # repo root (the folder holding Makefile)


def _merge(a, b):
    """Recursively merge dict b into a copy of dict a (b wins)."""
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(name, quick=False):
    """Return the merged config for experiment `name`. quick=True shrinks it for smoke tests."""
    cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    exp = ROOT / "configs" / f"{name}.yaml"
    if exp.exists():
        cfg = _merge(cfg, yaml.safe_load(exp.read_text()))
    quick_over = cfg.pop("quick", {})
    cfg["quick"] = bool(quick)
    if quick:
        cfg = _merge(cfg, quick_over)
    # Make paths absolute so scripts work from any directory.
    cfg["paths"] = {k: str(ROOT / v) for k, v in cfg["paths"].items()}
    return cfg
