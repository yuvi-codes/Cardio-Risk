"""Layer 4 - probability calibration (Platt scaling vs isotonic regression,
selected by Brier score on the calibration partition) and calibration metrics."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _fit_mapper(method: str, p, y):
    if method == "platt":
        return LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    if method == "isotonic":
        return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    raise ValueError(method)


def _apply_mapper(method: str, mapper, p):
    if method == "raw" or mapper is None:
        return np.asarray(p, dtype=float)
    if method == "platt":
        return mapper.predict_proba(logit(p).reshape(-1, 1))[:, 1]
    return np.clip(mapper.predict(p), 0.0, 1.0)


class CalibratedModel(ClassifierMixin, BaseEstimator):
    """A fitted pipeline followed by a fitted 1-D probability calibrator.
    Behaves like a prefit scikit-learn classifier (usable by MAPIE)."""

    _estimator_type = "classifier"

    def __init__(self, base=None, method: str = "raw", mapper=None):
        self.base = base
        self.method = method
        self.mapper = mapper
        self.classes_ = np.array([0, 1])

    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y=None):  # already fitted: calibration is done by select_calibration
        return self

    def raw_proba(self, X):
        return self.base.predict_proba(X)[:, 1]

    def predict_proba(self, X):
        q = _apply_mapper(self.method, self.mapper, self.raw_proba(X))
        return np.column_stack([1 - q, q])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def select_calibration(base, X_cal, y_cal, seed: int, folds: int = 5):
    """Fit Platt and isotonic on the calibration partition; keep the one with
    the lower (out-of-fold, so not optimistically biased) Brier score."""
    y_cal = np.asarray(y_cal)
    p = base.predict_proba(X_cal)[:, 1]
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = {"raw": brier_score_loss(y_cal, p)}
    for method in ("platt", "isotonic"):
        oof = np.zeros_like(p)
        for tr, te in cv.split(p.reshape(-1, 1), y_cal):
            oof[te] = _apply_mapper(method, _fit_mapper(method, p[tr], y_cal[tr]), p[te])
        scores[method] = brier_score_loss(y_cal, oof)
    chosen = min(("platt", "isotonic"), key=scores.get)
    model = CalibratedModel(base, chosen, _fit_mapper(chosen, p, y_cal))
    return model, {"chosen": chosen, "brier_cv": {k: round(float(v), 5) for k, v in scores.items()}}


def fixed_calibration(base, method, X_cal, y_cal):
    p = base.predict_proba(X_cal)[:, 1]
    mapper = None if method == "raw" else _fit_mapper(method, p, np.asarray(y_cal))
    return CalibratedModel(base, method, mapper)


# ----------------------------------------------------------------- metrics
def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE with equal-frequency bins."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    ece = 0.0
    for b in np.array_split(order, n_bins):
        if len(b):
            ece += len(b) / len(p) * abs(y[b].mean() - p[b].mean())
    return float(ece)


def calibration_slope(y, p) -> float:
    """Slope of logistic recalibration y ~ a + b*logit(p); 1 = ideal,
    <1 = predictions too extreme (over-confident)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0])


def calibration_curve_points(y, p, n_bins: int = 10):
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    xs, ys, ns = [], [], []
    for b in np.array_split(order, n_bins):
        if len(b):
            xs.append(p[b].mean()); ys.append(y[b].mean()); ns.append(len(b))
    return np.array(xs), np.array(ys), np.array(ns)


def prob_metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    two = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "prevalence": round(float(y.mean()), 4),
        "mean_predicted": round(float(p.mean()), 4),
        "auc": round(float(roc_auc_score(y, p)), 4) if two else None,
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])), 5),
        "ece": round(expected_calibration_error(y, p), 5),
        "o_e_ratio": round(float(y.mean() / max(p.mean(), EPS)), 4),
        "calibration_slope": round(calibration_slope(y, p), 4) if two else None,
    }


def bootstrap_ci(y, p, n_boot: int, seed: int) -> dict:
    """95% percentile bootstrap CIs for AUC and Brier."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs, briers = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
        briers.append(brier_score_loss(y[idx], p[idx]))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {"auc_ci95": q(aucs), "brier_ci95": q(briers)}
