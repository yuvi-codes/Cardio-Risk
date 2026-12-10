"""Figure helpers (matplotlib, headless)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .calibration import calibration_curve_points  # noqa: E402

PALETTE = ["#2a6fdb", "#e4572e", "#29a36a", "#8e5bd8", "#f2a541", "#5c6b73", "#d64d9a"]


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def reliability(curves: dict, title: str, path):
    """curves: {label: (y, p)}"""
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="#999", lw=1, label="perfect calibration")
    hi = 0.0
    for i, (name, (y, p)) in enumerate(curves.items()):
        x, o, _ = calibration_curve_points(y, p, 10)
        hi = max(hi, x.max(), o.max())
        ax.plot(x, o, marker="o", ms=4, c=PALETTE[i % len(PALETTE)], label=name)
    lim = min(1.0, hi * 1.1 + 0.02)
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Mean predicted risk (decile)",
           ylabel="Observed event rate", title=title)
    ax.legend(fontsize=8)
    _save(fig, path)


def roc(curves: dict, title: str, path):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="#999", lw=1)
    for i, (name, (y, p, auc)) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, c=PALETTE[i % len(PALETTE)], label=f"{name} (AUC {auc:.3f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, path)


def coverage(rows, title, path):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    nom = [r["nominal"] for r in rows]
    ax.plot([min(nom), 1], [min(nom), 1], ls="--", c="#999", lw=1, label="nominal = empirical")
    ax.plot(nom, [r["empirical"] for r in rows], marker="o", c=PALETTE[0], label="empirical (holdout)")
    ax.set(xlabel="Nominal coverage (1 - alpha)", ylabel="Empirical coverage", title=title)
    ax.legend(fontsize=8)
    _save(fig, path)


def shap_beeswarm(ex, title, path, max_display=14):
    shap.plots.beeswarm(ex, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.5, 5.5)
    plt.title(title, fontsize=10)
    _save(fig, path)


def shap_waterfall(ex_row, title, path):
    shap.plots.waterfall(ex_row, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.5, 5)
    plt.title(title, fontsize=10)
    _save(fig, path)


def profile_compare(df, names, title, path):
    feats = list(df.index)
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(feats)), 4.6))
    x = np.arange(len(feats))
    for i, n in enumerate(names):
        ax.bar(x + i * w - 0.4 + w / 2, df[n].values, w, label=n, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x, feats, rotation=30, ha="right", fontsize=8)
    ax.set(ylabel="Share of mean |SHAP|", title=title)
    ax.legend(fontsize=8)
    _save(fig, path)


def stability(R, top, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.boxplot([R[c].values for c in top], tick_labels=top, vert=True)
    ax.set(ylabel="Rank across bootstrap resamples (1 = most important)", title=title)
    ax.invert_yaxis()
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    _save(fig, path)


def fairness_panel(frame, group_cols, tables, title, path):
    """Top row: 90% risk-range width by group. Bottom: TPR / FPR / coverage."""
    k = len(group_cols)
    fig, axes = plt.subplots(2, k, figsize=(5.2 * k, 7.5), squeeze=False)
    for j, g in enumerate(group_cols):
        from .fairness import group_order
        groups = sorted(frame[g].unique(), key=group_order)
        axes[0, j].boxplot([frame.loc[frame[g] == v, "rng_width"] for v in groups], tick_labels=groups,
                           showfliers=False)
        axes[0, j].set(title=f"90% risk-range width by {g}", ylabel="90% risk-range width")
        t = tables[g]
        x = np.arange(len(t))
        for i, (m, c) in enumerate([("TPR", PALETTE[0]), ("FPR", PALETTE[1]), ("coverage", PALETTE[2])]):
            axes[1, j].bar(x + (i - 1) * 0.27, t[m], 0.27, label=m, color=c)
        axes[1, j].set_xticks(x, t["group"])
        axes[1, j].set(ylim=(0, 1.05), title=f"Error rates and conformal coverage by {g}")
        axes[1, j].legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    _save(fig, path)
