"""Layer 6 - SHAP explainability: global profiles, cross-dataset attribution
shift, local (waterfall) explanations, and bootstrap rank stability."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .config import label
from .preprocessing import unscaled_view


class PipelineExplainer:
    """TreeSHAP for the XGBoost step of a fitted pipeline. Attributions are on
    the model's log-odds scale. The calibration map is monotone, so it keeps
    the feature *ranking* but not additivity; explanations therefore refer to
    the base model, as is standard."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.explainer = shap.TreeExplainer(pipe.named_steps["clf"])

    def __call__(self, X: pd.DataFrame) -> shap.Explanation:
        X_t = self.pipe.named_steps["prep"].transform(X)
        ex = self.explainer(X_t)
        return shap.Explanation(values=ex.values, base_values=ex.base_values,
                                data=unscaled_view(self.pipe, X, X_t).values,
                                feature_names=[label(c) for c in X_t.columns])

    def feature_names(self, X):
        return list(self.pipe.named_steps["prep"].transform(X.head(1)).columns)


def importance_profile(ex: shap.Explanation) -> pd.Series:
    """Mean |SHAP| per feature, normalised to sum to 1 (attribution share)."""
    imp = pd.Series(np.abs(ex.values).mean(axis=0), index=ex.feature_names)
    return imp / imp.sum()


def compare_profiles(profiles: dict) -> pd.DataFrame:
    """profiles: {dataset_name: importance Series}. The first one is the
    reference (development holdout). Adds shift columns vs. the reference."""
    names = list(profiles)
    df = pd.DataFrame(profiles)
    ref = names[0]
    df[f"rank_{ref}"] = df[ref].rank(ascending=False).astype(int)
    for n in names[1:]:
        df[f"shift_{n}"] = df[n] - df[ref]
        df[f"rank_{n}"] = df[n].rank(ascending=False).astype(int)
    return df.sort_values(ref, ascending=False)


def rank_stability(ex: shap.Explanation, n_boot: int, top_k: int, seed: int):
    """Section III-H: SHAP on bootstrap resamples of the holdout; rank variance
    of the top-k features. (TreeSHAP values are per-patient deterministic, so
    resampling patients' attributions is identical to re-running SHAP on each
    resample.)"""
    rng = np.random.default_rng(seed)
    absv = np.abs(ex.values)
    names = np.array(ex.feature_names)
    full_rank = pd.Series(absv.mean(0), index=names).rank(ascending=False)
    ranks = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(absv), len(absv))
        ranks.append(pd.Series(absv[idx].mean(0), index=names).rank(ascending=False))
    R = pd.DataFrame(ranks)
    top = full_rank.sort_values().index[:top_k]
    table = pd.DataFrame({
        "full_sample_rank": full_rank,
        "mean_rank": R.mean(), "rank_variance": R.var(ddof=1),
        "min_rank": R.min(), "max_rank": R.max(),
    }).sort_values("full_sample_rank")
    top_var = float(table.loc[top, "rank_variance"].mean())
    same_top_set = float(np.mean([set(r.sort_values().index[:top_k]) == set(top) for _, r in R.iterrows()]))
    summary = {
        "top_features": list(top), "mean_top_k_rank_variance": round(top_var, 4),
        "frac_resamples_same_top_k_set": round(same_top_set, 3),
        "verdict": "stable" if top_var < 0.5 else ("moderately stable" if top_var < 1.5 else "unstable - treat with caution"),
    }
    return table, R, summary


def top_contributions(ex_row: shap.Explanation, k: int = 5):
    """[(feature label, displayed value, shap value)] sorted by |shap|."""
    order = np.argsort(-np.abs(ex_row.values))[:k]
    return [(ex_row.feature_names[i], float(ex_row.data[i]), float(ex_row.values[i])) for i in order]


def plain_language(contribs) -> list:
    out = []
    for name, value, s in contribs:
        direction = "raises" if s > 0 else "lowers"
        strength = "strongly " if abs(s) > 0.4 else ("" if abs(s) > 0.1 else "slightly ")
        if value in (0.0, 1.0) and ("sex" in name.lower() or "=" in name or name in (
                "Hypertension", "Diabetes", "Previous stroke", "On blood-pressure medication",
                "Exercise-induced angina", "Fasting blood sugar > 120 mg/dl")):
            shown = "yes" if value == 1.0 else "no"
        else:
            shown = f"{value:.3g}"
        out.append(f"{name} ({shown}) {strength}{direction} the estimated risk.")
    return out
