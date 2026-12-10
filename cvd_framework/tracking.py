"""Light-weight experiment tracking: every run gets a folder holding its config,
seed, library versions, metrics and figures, plus a row in runs/index.csv."""
from __future__ import annotations

import csv
import json
import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from .config import RUNS_DIR

TRACKED_PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "shap", "MAPIE", "scipy", "matplotlib"]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    return o


def environment() -> dict:
    vers = {}
    for p in TRACKED_PACKAGES:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": vers}


class RunTracker:
    def __init__(self, seed: int, root: Path = RUNS_DIR, tag: str = ""):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}_seed{seed}{('_' + tag) if tag else ''}"
        self.dir = Path(root) / self.run_id
        self.fig_dir = self.dir / "figures"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.root = Path(root)
        self.metrics: dict = {}
        self.params: dict = {"seed": seed, "run_id": self.run_id, "started": stamp,
                             "environment": environment()}

    def log_params(self, **kw):
        self.params.update(kw)
        self._dump("params.json", self.params)

    def log_metrics(self, key: str, value):
        self.metrics[key] = value
        self._dump("metrics.json", self.metrics)

    def save_table(self, name: str, df):
        df.to_csv(self.dir / f"{name}.csv", index=True)

    def fig_path(self, name: str) -> Path:
        return self.fig_dir / f"{name}.png"

    def _dump(self, name, obj):
        (self.dir / name).write_text(json.dumps(_jsonable(obj), indent=2), encoding="utf-8")

    def finish(self, headline: dict):
        index = self.root / "index.csv"
        new = not index.exists()
        row = {"run_id": self.run_id, "seed": self.params["seed"], **headline}
        with index.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
