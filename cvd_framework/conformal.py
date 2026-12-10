"""Layer 5 - uncertainty quantification.

Two complementary, distribution-free conformal tools are built on the
*calibrated* model:

1. MAPIE split-conformal prediction sets (LAC score) at alpha = 0.10. For each
   patient the set is {0}, {1} or {0,1}; the true outcome lies in the set with
   probability >= 90% (marginal guarantee under exchangeability).
2. Inductive Venn-Abers predictors, which turn the score into a patient-level
   *probability interval* [p0, p1] with a finite-sample calibration-validity
   guarantee. This gives the "72% -> 65%-81%" style risk range the paper
   describes. Its width grows where calibration data are sparse, i.e. for
   patients with unusual feature profiles - the signal the fairness layer
   compares across subgroups. It is fitted on the raw model scores of the
   partition used by the probability calibrator (Venn-Abers is itself an
   isotonic calibrator, so the isotonic point estimate always lies inside
   [p0, p1]); that partition was never used to train the model, so validity holds.
"""
from __future__ import annotations

import numpy as np
from mapie.classification import SplitConformalClassifier
from sklearn.isotonic import IsotonicRegression


def fit_conformal(model, X_conf, y_conf, alpha: float):
    mapie = SplitConformalClassifier(estimator=model, confidence_level=1 - alpha,
                                     conformity_score="lac", prefit=True)
    mapie.conformalize(X_conf, np.asarray(y_conf))
    return mapie


def prediction_sets(mapie, X) -> np.ndarray:
    """Boolean array (n, 2): column k True if class k is in the set."""
    _, sets = mapie.predict_set(X)
    return np.asarray(sets[:, :, 0], dtype=bool)


def set_labels(sets: np.ndarray) -> np.ndarray:
    names = {(False, False): "{}", (True, False): "{0}", (False, True): "{1}", (True, True): "{0,1}"}
    return np.array([names[(bool(a), bool(b))] for a, b in sets])


def conformal_metrics(sets: np.ndarray, y) -> dict:
    y = np.asarray(y).astype(int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    return {
        "coverage": round(float(covered.mean()), 4),
        "mean_set_size": round(float(size.mean()), 4),
        "frac_singleton": round(float((size == 1).mean()), 4),
        "frac_ambiguous": round(float((size == 2).mean()), 4),
        "frac_empty": round(float((size == 0).mean()), 4),
        "coverage_y1": round(float(covered[y == 1].mean()), 4) if (y == 1).any() else None,
        "coverage_y0": round(float(covered[y == 0].mean()), 4) if (y == 0).any() else None,
    }


def coverage_curve(model, X_conf, y_conf, X_test, y_test, alphas):
    """Empirical vs nominal coverage over a range of alphas (guarantee check)."""
    rows = []
    for a in alphas:
        sets = prediction_sets(fit_conformal(model, X_conf, y_conf, a), X_test)
        m = conformal_metrics(sets, y_test)
        rows.append({"alpha": float(a), "nominal": 1 - float(a), "empirical": m["coverage"],
                     "mean_set_size": m["mean_set_size"]})
    return rows


class VennAbers:
    """Inductive Venn-Abers predictor on top of a (calibrated) score."""

    def __init__(self):
        self.scores_ = None
        self.y_ = None

    def fit(self, scores, y):
        self.scores_ = np.asarray(scores, dtype=float)
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict_interval(self, scores):
        scores = np.asarray(scores, dtype=float)
        p0 = np.empty_like(scores)
        p1 = np.empty_like(scores)
        x = np.append(self.scores_, 0.0)
        for i, s in enumerate(scores):
            x[-1] = s
            for lab, out in ((0.0, p0), (1.0, p1)):
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(x, np.append(self.y_, lab))
                out[i] = iso.predict([s])[0]
        lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
        merged = hi / (1.0 - lo + hi)          # log-loss optimal single probability
        return lo, hi, merged


class BootstrapRiskRange:
    """Patient-level risk range from model (epistemic) uncertainty.

    The tuned pipeline is refitted on ``n_members`` bootstrap resamples of the
    training partition, and each member gets its own calibrator (same method as
    the deployed model) fitted on a bootstrap resample of the calibration-fit
    partition. A patient's range is the central ``level`` percentile interval of
    the members' calibrated risks. It is centred on the deployed calibrated
    estimate and widens for patients whose feature profile is poorly covered by
    the training data - the quantity the fairness layer compares across
    subgroups. It carries no distribution-free guarantee; that role is played by
    the MAPIE prediction sets and the Venn-Abers validity interval.
    """

    def __init__(self, n_members: int = 30, level: float = 0.90, seed: int = 0):
        self.n_members = n_members
        self.level = level
        self.seed = seed

    def fit(self, pipe, method, X_train, y_train, X_cal, y_cal):
        from sklearn.base import clone

        from .calibration import fixed_calibration
        rng = np.random.default_rng(self.seed)
        y_train, y_cal = np.asarray(y_train), np.asarray(y_cal)
        self.members_ = []
        while len(self.members_) < self.n_members:
            i = rng.integers(0, len(y_train), len(y_train))
            j = rng.integers(0, len(y_cal), len(y_cal))
            if len(np.unique(y_train[i])) < 2 or len(np.unique(y_cal[j])) < 2:
                continue
            m = clone(pipe).fit(X_train.iloc[i], y_train[i])
            self.members_.append(fixed_calibration(m, method, X_cal.iloc[j], y_cal[j]))
        return self

    def member_probs(self, X) -> np.ndarray:
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.members_])

    def predict_interval(self, X):
        P = self.member_probs(X)
        a = (1 - self.level) / 2
        return np.quantile(P, a, axis=1), np.quantile(P, 1 - a, axis=1)
