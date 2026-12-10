"""Layer 3 - XGBoost (primary) and Logistic Regression (calibrated baseline),
tuned with GridSearchCV + stratified 5-fold CV on the training partition."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import Config, ExperimentSpec
from .preprocessing import build_preprocessor


def param_grids(cfg: Config) -> dict:
    if cfg.quick:
        return {
            "xgboost": {"clf__max_depth": [2, 3], "clf__n_estimators": [100]},
            "logistic_regression": {"clf__C": [0.1, 1.0]},
        }
    return {
        "xgboost": {
            "clf__max_depth": [2, 3, 4],
            "clf__n_estimators": [150, 400],
            "clf__learning_rate": [0.02, 0.06],
            "clf__min_child_weight": [1, 5],
            "clf__reg_lambda": [1.0, 10.0],
            "clf__subsample": [0.8],
            "clf__colsample_bytree": [0.8],
        },
        "logistic_regression": {
            "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0],
            "clf__penalty": ["l1", "l2"],
        },
    }


def make_estimator(kind: str, cfg: Config):
    if kind == "xgboost":
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                             n_jobs=4, random_state=cfg.seed, verbosity=0)
    if kind == "logistic_regression":
        return LogisticRegression(solver="liblinear", max_iter=5000, random_state=cfg.seed)
    raise ValueError(kind)


def tune(kind: str, spec: ExperimentSpec, X, y, cfg: Config):
    """Return (best fitted pipeline, search summary)."""
    pipe = Pipeline([("prep", build_preprocessor(spec)), ("clf", make_estimator(kind, cfg))])
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    search = GridSearchCV(pipe, param_grids(cfg)[kind], scoring=cfg.grid_scoring, cv=cv,
                          # XGBoost threads internally; running it inside joblib worker
                          # processes can crash its native library on Windows.
                          n_jobs=1 if kind == "xgboost" else -1, refit=True, error_score="raise")
    search.fit(X, y)
    best = {k.replace("clf__", ""): (v.item() if isinstance(v, np.generic) else v)
            for k, v in search.best_params_.items()}
    summary = {
        "best_params": best,
        "cv_best_score": round(float(search.best_score_), 4),
        "cv_best_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
        "n_candidates": int(len(search.cv_results_["params"])),
        "scoring": cfg.grid_scoring,
    }
    return search.best_estimator_, summary
