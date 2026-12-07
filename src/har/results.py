"""One JSON file per run, and loaders for the figure script (figures read ONLY these files)."""
import json
import subprocess
from pathlib import Path

from .config import ROOT


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


def run_name(meta, seed):
    aug = "__aug" if meta.get("aug") else ""
    tag = meta["data_tag"].replace("->", "_to_")      # '>' is illegal in Windows filenames
    return f"{meta['exp']}__{tag}__{meta['model']}__{meta['protocol']}{aug}__seed{seed}.json"


def save_run(results_dir, run):
    path = Path(results_dir) / run_name(run["meta"], run["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run))
    return path


def load_runs(results_dir, **filters):
    """All runs whose meta matches the given key=value filters."""
    runs = []
    for p in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(p.read_text())
        if all(r["meta"].get(k) == v for k, v in filters.items()):
            runs.append(r)
    return runs
