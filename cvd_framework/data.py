"""Layer 1 - input datasets: loaders, label harmonisation, feature alignment."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DIR
from .lrs import pack_years

UCI_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
            "exang", "oldpeak", "slope", "ca", "thal", "num"]

UCI_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}
DATASET_TITLES = {
    "framingham": "Framingham Heart Study",
    "framingham_harmonised": "Framingham (harmonised features)",
    "cleveland": "UCI Cleveland", "statlog": "UCI Statlog (Heart)",
    "hungarian": "UCI Hungarian", "switzerland": "UCI Switzerland", "va": "UCI VA Long Beach",
}
SOURCES = {
    "framingham": "framingham.csv - Framingham Heart Study teaching dataset (Kaggle / BioLINCC)",
    "cleveland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "statlog": "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/heart/heart.dat",
    "hungarian": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data",
    "switzerland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data",
    "va": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data",
}


class DatasetMissing(FileNotFoundError):
    pass


def _require(path: Path) -> Path:
    if not path.exists():
        raise DatasetMissing(f"{path.name} not found in {path.parent}")
    return path


def load_framingham(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = pd.read_csv(_require(raw_dir / "framingham.csv"))
    expected = {"male", "age", "currentSmoker", "cigsPerDay", "TenYearCHD", "sysBP", "totChol"}
    if not expected.issubset(df.columns):
        raise ValueError(f"framingham.csv is missing columns: {expected - set(df.columns)}")
    df["smoking_pack_years"] = pack_years(df["cigsPerDay"], df["age"], df["currentSmoker"])
    # a current smoker with unknown cigs/day has unknown pack-years
    df.loc[(df["currentSmoker"] == 1) & df["cigsPerDay"].isna(), "smoking_pack_years"] = np.nan
    df["target"] = df["TenYearCHD"].astype(int)
    return df


def load_uci(name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    if name == "statlog":
        df = pd.read_csv(_require(raw_dir / "heart.dat"), sep=r"\s+", header=None, names=UCI_COLS)
        df["target"] = (df["num"] == 2).astype(int)          # 1 = absent, 2 = present
    else:
        df = pd.read_csv(_require(raw_dir / UCI_FILES[name]), header=None, names=UCI_COLS,
                         na_values=["?", "-9", "-9.0"])
        df["target"] = (df["num"] > 0).astype(int)           # 0 = <50% narrowing
    df = df.apply(pd.to_numeric, errors="coerce")
    # physiologically impossible zeros are missing-value codes (Switzerland, VA)
    for col in ("chol", "trestbps"):
        df.loc[df[col] == 0, col] = np.nan
    return df


def harmonise_framingham(df: pd.DataFrame) -> pd.DataFrame:
    """Map Framingham onto the five features shared with the UCI cohorts."""
    out = pd.DataFrame({
        "age": df["age"], "sex": df["male"], "sysBP": df["sysBP"], "totChol": df["totChol"],
    })
    fbs = (df["glucose"] > 120).astype(float)
    fbs[df["glucose"].isna()] = df.loc[df["glucose"].isna(), "diabetes"].astype(float)
    out["high_fbs"] = fbs
    out["target"] = df["target"]
    return out


def harmonise_uci(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "age": df["age"], "sex": df["sex"], "sysBP": df["trestbps"], "totChol": df["chol"],
        "high_fbs": df["fbs"], "target": df["target"],
    })


def load(name: str, harmonised: bool = False, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load a dataset by key. ``harmonised`` maps UCI data to the transfer features."""
    if name == "framingham":
        return load_framingham(raw_dir)
    if name == "framingham_harmonised":
        return harmonise_framingham(load_framingham(raw_dir))
    df = load_uci(name, raw_dir)
    return harmonise_uci(df) if harmonised else df


def row_overlap(a: pd.DataFrame, b: pd.DataFrame, cols) -> float:
    """Fraction of rows of ``b`` that also appear verbatim in ``a`` (on ``cols``)."""
    cols = [c for c in cols if c in a.columns and c in b.columns]
    ka = set(map(tuple, a[cols].round(2).astype(str).values))
    kb = list(map(tuple, b[cols].round(2).astype(str).values))
    return float(np.mean([k in ka for k in kb])) if kb else 0.0
