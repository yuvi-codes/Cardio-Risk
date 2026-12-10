"""Layer 7 (fairness part) - group fairness (Equal Opportunity, Equalized Odds)
*and* uncertainty-based fairness (conformal set size, coverage, Venn-Abers
interval width) across demographic subgroups."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def age_band(age, bands=(50, 60)) -> np.ndarray:
    lo, hi = bands
    age = np.asarray(age)
    return np.where(age < lo, f"<{lo}", np.where(age < hi, f"{lo}-{hi - 1}", f">={hi}"))


def _rates(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tpr = yhat[y == 1].mean() if (y == 1).any() else np.nan
    fpr = yhat[y == 0].mean() if (y == 0).any() else np.nan
    ppv = y[yhat == 1].mean() if (yhat == 1).any() else np.nan
    return tpr, fpr, ppv


def group_order(g) -> tuple:
    """Natural order for group labels: '<50' < '50-59' < '>=60'; others alphabetical."""
    g = str(g)
    return (0 if g.startswith("<") else 2 if g.startswith(">") else 1, g)


def group_table(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """``frame`` columns: y, p, yhat, covered, set_size, rng_width, va_width, + group_col."""
    rows = []
    for g, d in frame.groupby(group_col, sort=True):
        tpr, fpr, ppv = _rates(d["y"], d["yhat"])
        rows.append({
            "group": str(g), "n": len(d), "prevalence": d["y"].mean(),
            "auc": roc_auc_score(d["y"], d["p"]) if d["y"].nunique() == 2 else np.nan,
            "TPR": tpr, "FPR": fpr, "PPV": ppv,
            "coverage": d["covered"].mean(), "mean_set_size": d["set_size"].mean(),
            "ambiguous_rate": (d["set_size"] == 2).mean(),
            "mean_range_width": d["rng_width"].mean(), "median_range_width": d["rng_width"].median(),
            "mean_va_width": d["va_width"].mean(),
        })
    return pd.DataFrame(sorted(rows, key=lambda r: group_order(r["group"])))


def fairness_gaps(frame: pd.DataFrame, group_col: str, n_boot: int = 300, seed: int = 0) -> dict:
    """Equal Opportunity gap (max-min TPR), Equalized Odds gap
    (max of TPR gap, FPR gap), uncertainty gaps, bootstrap CIs, and a
    non-parametric test of whether interval width differs between groups."""
    def gaps(d):
        t = group_table(d, group_col)
        return {
            "equal_opportunity_gap": float(t["TPR"].max() - t["TPR"].min()),
            "fpr_gap": float(t["FPR"].max() - t["FPR"].min()),
            "equalized_odds_gap": float(max(t["TPR"].max() - t["TPR"].min(),
                                            t["FPR"].max() - t["FPR"].min())),
            "coverage_gap": float(t["coverage"].max() - t["coverage"].min()),
            "ambiguous_rate_gap": float(t["ambiguous_rate"].max() - t["ambiguous_rate"].min()),
            "range_width_ratio": float(t["mean_range_width"].max() / max(t["mean_range_width"].min(), 1e-9)),
        }

    point = gaps(frame)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in point}
    for _ in range(n_boot):
        d = frame.iloc[rng.integers(0, len(frame), len(frame))]
        if d.groupby(group_col)["y"].nunique().min() < 2:
            continue
        for k, v in gaps(d).items():
            boot[k].append(v)
    out = {}
    for k, v in point.items():
        b = np.array(boot[k])
        out[k] = {"value": round(v, 4),
                  "ci95": [round(float(np.nanpercentile(b, 2.5)), 4),
                           round(float(np.nanpercentile(b, 97.5)), 4)] if len(b) else None}
    groups = [d["rng_width"].values for _, d in frame.groupby(group_col)]
    if len(groups) == 2:
        stat, pval = mannwhitneyu(*groups)
        test = "Mann-Whitney U"
    else:
        stat, pval = kruskal(*groups)
        test = "Kruskal-Wallis H"
    out["range_width_difference_test"] = {"test": test, "statistic": round(float(stat), 3),
                                       "p_value": float(f"{pval:.3g}")}
    return out
