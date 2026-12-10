"""Section III-E - Lifestyle Risk Score (LRS).

LRS = 0.2 * sum of the five normalised components, each component scaled to
[0, 1] (1 = worst) using fixed, documented reference ranges. Fixed ranges mean
the score uses no statistics from any data partition, so it cannot leak.

When only some components are measured (e.g. Framingham records smoking but not
sleep, activity, sedentary time or alcohol) the equal weights are re-normalised
over the available components, so the score stays on the same 0-1 scale. Per
row, a missing component is skipped rather than invalidating the whole score
(the "graceful degradation" the paper lists as future work); the training
pipeline still applies listwise deletion before this step, as the paper says.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# name: (low, high, higher_is_worse, unit / description)
LRS_COMPONENTS = {
    "sleep_variability_h": (0.0, 2.5, True, "SD of nightly sleep duration within a week (hours)"),
    "physical_activity_met_h": (0.0, 30.0, False, "Weekly physical activity (MET-hours / week)"),
    "smoking_pack_years": (0.0, 60.0, True, "Smoking history (pack-years)"),
    "sedentary_h_per_day": (0.0, 16.0, True, "Daily sedentary time (hours)"),
    "alcohol_units_per_week": (0.0, 40.0, True, "Alcohol consumption (units / week)"),
}
WEIGHT = 0.2  # equal weights - deliberate simplifying assumption (paper III-E)


def normalise_component(name: str, values) -> np.ndarray:
    lo, hi, worse_high, _ = LRS_COMPONENTS[name]
    v = np.clip((np.asarray(values, dtype=float) - lo) / (hi - lo), 0.0, 1.0)
    return v if worse_high else 1.0 - v


def lifestyle_risk_score(df: pd.DataFrame, components=None) -> pd.Series:
    """Compute the LRS for every row of ``df``.

    With all five components present this is exactly 0.2 * sum(normalised).
    """
    components = list(components or LRS_COMPONENTS)
    unknown = set(components) - set(LRS_COMPONENTS)
    if unknown:
        raise ValueError(f"Unknown LRS components: {unknown}")
    norm = np.column_stack([normalise_component(c, df[c]) for c in components])
    w = np.where(np.isnan(norm), 0.0, WEIGHT)
    total_w = w.sum(axis=1)
    score = np.where(total_w > 0, np.nansum(norm * w, axis=1) / np.where(total_w > 0, total_w, 1), np.nan)
    return pd.Series(score, index=df.index, name="LRS")


def pack_years(cigs_per_day, age, current_smoker, start_age: float = 18.0) -> np.ndarray:
    """Pack-years proxy for Framingham, which records cigarettes/day but not
    smoking duration: (cigs/day / 20) * (age - start_age), assuming smoking began
    at ``start_age``. Non-smokers -> 0."""
    cigs = np.asarray(cigs_per_day, dtype=float)
    age = np.asarray(age, dtype=float)
    smoker = np.asarray(current_smoker, dtype=float)
    py = cigs / 20.0 * np.clip(age - start_age, 0, None)
    py = np.where(smoker == 0, 0.0, py)
    return py


class LifestyleRiskScore(BaseEstimator, TransformerMixin):
    """Pipeline step: appends the ``LRS`` column and drops its raw components."""

    def __init__(self, components=("smoking_pack_years",), drop_components: bool = True):
        self.components = components
        self.drop_components = drop_components

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["LRS"] = lifestyle_risk_score(X, self.components).values
        if self.drop_components:
            X = X.drop(columns=list(self.components))
        return X

    def set_output(self, *, transform=None):  # always returns pandas
        return self
