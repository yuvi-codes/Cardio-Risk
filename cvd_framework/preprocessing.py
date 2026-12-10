"""Layer 2 - cleaning, missing-value policy, three-way split, leakage-safe transforms."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Config, ExperimentSpec
from .lrs import LifestyleRiskScore


def apply_missing_policy(df: pd.DataFrame, cols, threshold: float):
    """Listwise deletion for columns with <= ``threshold`` missingness; columns
    above it are kept (with NaN) and imputed later by a train-fitted imputer.

    Deleting rows is a per-row decision that uses no cross-row statistics, so
    doing it before the split cannot leak information."""
    miss = df[cols].isna().mean()
    impute_cols = sorted(miss[miss > threshold].index)
    delete_cols = [c for c in cols if c not in impute_cols]
    before = len(df)
    out = df.dropna(subset=delete_cols + ["target"]).reset_index(drop=True)
    info = {
        "rows_before": before, "rows_after": len(out), "rows_deleted": before - len(out),
        "missing_fraction": {k: round(float(v), 4) for k, v in miss.items() if v > 0},
        "imputed_columns": impute_cols, "listwise_columns": [c for c in delete_cols if miss[c] > 0],
    }
    return out, info


def three_way_split(df: pd.DataFrame, cfg: Config):
    """Stratified 60/20/20 train / calibration / holdout split (Section III-C)."""
    y = df["target"]
    hold_size = cfg.holdout_frac
    rest, hold = train_test_split(df, test_size=hold_size, stratify=y, random_state=cfg.seed)
    cal_size = cfg.calib_frac / (cfg.train_frac + cfg.calib_frac)
    train, cal = train_test_split(rest, test_size=cal_size, stratify=rest["target"], random_state=cfg.seed)
    return train.reset_index(drop=True), cal.reset_index(drop=True), hold.reset_index(drop=True)


def split_calibration(cal: pd.DataFrame, cfg: Config):
    """Return (calibrator-fit partition, conformal partition)."""
    if cfg.conformal_mode == "shared":
        return cal, cal
    a, b = train_test_split(cal, test_size=0.5, stratify=cal["target"], random_state=cfg.seed + 1)
    return a.reset_index(drop=True), b.reset_index(drop=True)


def build_preprocessor(spec: ExperimentSpec) -> Pipeline:
    """LRS feature engineering -> median imputation + standardisation of
    continuous features, one-hot categorical, pass-through binary. Every
    statistic is learned in ``fit`` (training partition only)."""
    transformers = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), list(spec.continuous)),
    ]
    if spec.binary:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), list(spec.binary)))
    if spec.categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                                  dtype=float), list(spec.categorical)))
    ct = ColumnTransformer(transformers, verbose_feature_names_out=False, remainder="drop")
    ct.set_output(transform="pandas")
    steps = []
    if spec.lrs_components:
        steps.append(("lrs", LifestyleRiskScore(components=tuple(spec.lrs_components))))
    steps.append(("columns", ct))
    return Pipeline(steps)


def unscaled_view(pipe: Pipeline, X: pd.DataFrame, X_t: pd.DataFrame) -> pd.DataFrame:
    """Human-readable feature values aligned to the transformed columns (used as
    the 'data' of SHAP plots so axes show mmHg, years, ... not z-scores)."""
    prep = pipe.named_steps["prep"]
    Z = prep.named_steps["lrs"].transform(X) if "lrs" in prep.named_steps else X
    out = pd.DataFrame(index=X_t.index)
    for c in X_t.columns:
        out[c] = Z[c].values if c in Z.columns else X_t[c].values
    return out
