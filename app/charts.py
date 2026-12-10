"""Interactive Altair charts for the front end."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from cvd_framework.calibration import calibration_curve_points
from ui import BLUE, GREEN, GREY, RED

PALETTE = [RED, BLUE, GREEN, "#8E5BD8", "#F2A541", "#5C6B73", "#D64D9A"]
FONT = "Inter, Segoe UI, sans-serif"


def _style(chart, height=320):
    return (chart.properties(height=height, padding={"left": 6, "right": 12, "top": 8, "bottom": 4},
                             autosize=alt.AutoSizeParams(type="fit", contains="padding"))
            .configure_view(strokeWidth=0)
            .configure_axis(labelFont=FONT, titleFont=FONT, gridColor="#EEF0F4", domainColor="#D1D5DB",
                            labelColor="#4B5563", titleColor="#374151", labelOverlap=False, labelPadding=6)
            .configure_axisX(labelAngle=0)
            .configure_legend(labelFont=FONT, titleFont=FONT, orient="bottom")
            .configure_title(font=FONT, anchor="start", fontSize=14))


# ------------------------------------------------------------------ patient-level
def shap_bars(contribs, height=300):
    df = pd.DataFrame([{"feature": n, "value": v, "shap": s, "abs": abs(s),
                        "effect": "raises risk" if s > 0 else "lowers risk"} for n, v, s in contribs])
    df["shown"] = df["value"].map(lambda v: f"{v:.3g}")
    base = alt.Chart(df).encode(
        y=alt.Y("feature:N", sort=alt.EncodingSortField("abs", order="descending"), title=None,
                axis=alt.Axis(labelLimit=260)))
    bars = base.mark_bar(cornerRadius=4, height=18).encode(
        x=alt.X("shap:Q", title="Contribution to risk (log-odds, SHAP)"),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[RED, BLUE]),
                        legend=alt.Legend(title=None)),
        tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("shown:N", title="value"),
                 alt.Tooltip("shap:Q", format="+.3f", title="SHAP")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#9CA3AF").encode(x="x:Q")
    return _style(bars + zero, height)


def population(hold: pd.DataFrame, risk: float, threshold: float, height=260):
    hist = alt.Chart(hold).mark_bar(color="#CBD5E1", cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("risk:Q", bin=alt.Bin(step=0.02), title="Calibrated 10-year risk", axis=alt.Axis(format="%")),
        y=alt.Y("count():Q", title="Patients (Framingham holdout)"),
        tooltip=[alt.Tooltip("count():Q", title="patients")])
    marks = pd.DataFrame({"x": [risk, threshold], "what": ["this patient", "decision threshold"]})
    rules = alt.Chart(marks).mark_rule(size=3).encode(
        x="x:Q", color=alt.Color("what:N", scale=alt.Scale(domain=["this patient", "decision threshold"],
                                                         range=[RED, "#111827"]), legend=alt.Legend(title=None)),
        strokeDash=alt.condition("datum.what == 'decision threshold'", alt.value([6, 4]), alt.value([1, 0])),
        tooltip=[alt.Tooltip("what:N"), alt.Tooltip("x:Q", format=".1%", title="risk")])
    return _style(hist + rules, height)


def whatif(rows: pd.DataFrame, height=230):
    """rows: scenario, risk, lo, hi"""
    base = alt.Chart(rows).encode(y=alt.Y("scenario:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)))
    err = base.mark_rule(size=3, color="#9CA3AF").encode(x=alt.X("lo:Q", title="10-year risk (90% range)",
                                                                  axis=alt.Axis(format="%")), x2="hi:Q")
    pts = base.mark_point(filled=True, size=220).encode(
        x="risk:Q", color=alt.Color("scenario:N", legend=None, scale=alt.Scale(range=[GREY, RED, BLUE, GREEN,
                                                                                         "#8E5BD8", "#F2A541"])),
        tooltip=[alt.Tooltip("scenario:N"), alt.Tooltip("risk:Q", format=".1%"),
                 alt.Tooltip("lo:Q", format=".1%", title="range low"), alt.Tooltip("hi:Q", format=".1%", title="range high")])
    txt = base.mark_text(dy=-14, fontSize=12, fontWeight="bold").encode(x="risk:Q", text=alt.Text("risk:Q", format=".1%"))
    return _style(err + pts + txt, height)


def waffle(n: int, hi: int, height=330):
    cells = []
    for i in range(100):
        status = "has an event" if i < n else ("may have an event (uncertainty range)" if i < hi else "no event")
        cells.append({"col": i % 10, "row": i // 10, "status": status})
    df = pd.DataFrame(cells)
    dom = ["has an event", "may have an event (uncertainty range)", "no event"]
    chart = alt.Chart(df).mark_rect(cornerRadius=4).encode(
        x=alt.X("col:O", axis=None, scale=alt.Scale(paddingInner=0.18)),
        y=alt.Y("row:O", axis=None, scale=alt.Scale(paddingInner=0.18)),
        color=alt.Color("status:N", scale=alt.Scale(domain=dom, range=[RED, "#F7A8B4", "#E5E7EB"]),
                        legend=alt.Legend(title=None, orient="bottom", direction="vertical", labelLimit=320)),
        tooltip=[alt.Tooltip("status:N")])
    return _style(chart.properties(width=height), height)


def lifestyle(comp: pd.DataFrame, height=210):
    base = alt.Chart(comp).encode(y=alt.Y("component:N", sort="-x", title=None, axis=alt.Axis(labelLimit=280)))
    bars = base.mark_bar(cornerRadius=4, height=16).encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="score (0 best, 1 worst)",
                axis=alt.Axis(values=[0, 0.5, 1], format=".1f")),
        color=alt.Color("score:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=[GREEN, "#F2C14E", RED]), legend=None),
        tooltip=[alt.Tooltip("component:N"), alt.Tooltip("your value:N"), alt.Tooltip("score:Q", format=".2f")])
    return _style(bars, height)


# ------------------------------------------------------------------ research-level
def reliability(curves: dict, height=340):
    rows = []
    for name, (y, p) in curves.items():
        x, o, n = calibration_curve_points(y, p, 10)
        rows += [{"cohort": name, "predicted": a, "observed": b, "n": int(c)} for a, b, c in zip(x, o, n)]
    df = pd.DataFrame(rows)
    hi = float(min(1.0, max(df["predicted"].max(), df["observed"].max()) * 1.08 + 0.02))
    sx = alt.Scale(domain=[0, hi], nice=False)
    xa = alt.X("x:Q", scale=sx, title="Mean predicted risk (decile)", axis=alt.Axis(format=".0%"))
    ya = alt.Y("y:Q", scale=sx, title="Observed event rate", axis=alt.Axis(format=".0%"))
    diag = alt.Chart(pd.DataFrame({"x": [0, hi], "y": [0, hi]})).mark_line(
        color="#9CA3AF", strokeDash=[5, 4]).encode(x=xa, y=ya)
    df = df.rename(columns={"predicted": "x", "observed": "y"})
    sel = alt.selection_point(fields=["cohort"], bind="legend")
    lines = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2.5).encode(
        x=xa, y=ya,
        color=alt.Color("cohort:N", scale=alt.Scale(range=PALETTE), legend=alt.Legend(title=None, columns=2)),
        opacity=alt.condition(sel, alt.value(1), alt.value(0.12)),
        tooltip=["cohort:N", alt.Tooltip("x:Q", format=".1%", title="predicted"),
                 alt.Tooltip("y:Q", format=".1%", title="observed"), "n:Q"],
    ).add_params(sel)
    return _style(diag + lines, height)


def roc(curves: dict, height=340):
    rows = []
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        idx = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 150)).astype(int))
        rows += [{"cohort": name, "FPR": fpr[i], "TPR": tpr[i]} for i in idx]
    df = pd.DataFrame(rows)
    sel = alt.selection_point(fields=["cohort"], bind="legend")
    diag = alt.Chart(pd.DataFrame({"a": [0, 1]})).mark_line(color="#9CA3AF", strokeDash=[5, 4]).encode(x="a:Q", y="a:Q")
    lines = alt.Chart(df).mark_line(strokeWidth=2.5, interpolate="step-after").encode(
        x=alt.X("FPR:Q", title="False positive rate"), y=alt.Y("TPR:Q", title="True positive rate"),
        color=alt.Color("cohort:N", scale=alt.Scale(range=PALETTE), legend=alt.Legend(title=None, columns=2)),
        opacity=alt.condition(sel, alt.value(1), alt.value(0.12)), tooltip=["cohort:N"]).add_params(sel)
    return _style(diag + lines, height)


def ci_dots(df: pd.DataFrame, value: str, lo: str, hi: str, label: str, color: str, title: str,
            ref: float | None = None, fmt: str = ".3f", height=None):
    height = height or max(150, 40 * df[label].nunique() + 50)
    base = alt.Chart(df).encode(y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)))
    layers = [base.mark_rule(size=3, color="#CBD5E1").encode(x=alt.X(f"{lo}:Q", title=title, axis=alt.Axis(tickCount=6),
                                                                    scale=alt.Scale(zero=False)), x2=f"{hi}:Q"),
              base.mark_point(filled=True, size=160).encode(
                  x=f"{value}:Q", color=alt.Color(f"{color}:N", scale=alt.Scale(range=PALETTE), legend=alt.Legend(title=None)),
                  tooltip=[f"{label}:N", alt.Tooltip(f"{value}:Q", format=fmt), alt.Tooltip(f"{lo}:Q", format=fmt),
                           alt.Tooltip(f"{hi}:Q", format=fmt)])]
    if ref is not None:
        layers.append(alt.Chart(pd.DataFrame({"r": [ref]})).mark_rule(color="#111827", strokeDash=[5, 4]).encode(x="r:Q"))
    return _style(alt.layer(*layers), height)


def grouped_bars(df: pd.DataFrame, x: str, y: str, color: str, title: str, fmt=".2f", ref=None,
                 domain=None, height=280):
    scale = alt.Scale(domain=domain) if domain else alt.Undefined
    bars = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X(f"{x}:N", title=None, sort=None, axis=alt.Axis(labelAngle=-25, labelLimit=150, labelAlign="right")),
        xOffset=alt.XOffset(f"{color}:N"),
        y=alt.Y(f"{y}:Q", title=title, scale=scale),
        color=alt.Color(f"{color}:N", scale=alt.Scale(range=PALETTE), legend=alt.Legend(title=None)),
        tooltip=[f"{x}:N", f"{color}:N", alt.Tooltip(f"{y}:Q", format=fmt)])
    layers = [bars]
    if ref is not None:
        layers.append(alt.Chart(pd.DataFrame({"r": [ref]})).mark_rule(color="#111827", strokeDash=[5, 4]).encode(y="r:Q"))
    return _style(alt.layer(*layers), height)


def coverage(curve, height=300):
    df = pd.DataFrame(curve)
    diag = alt.Chart(pd.DataFrame({"a": [df["nominal"].min() - 0.02, 1]})).mark_line(
        color="#9CA3AF", strokeDash=[5, 4]).encode(x=alt.X("a:Q", scale=alt.Scale(zero=False)),
                                                   y=alt.Y("a:Q", scale=alt.Scale(zero=False)))
    line = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=90, filled=True), color=RED, strokeWidth=2.5).encode(
        x=alt.X("nominal:Q", title="Nominal coverage (1 - α)", axis=alt.Axis(format="%")),
        y=alt.Y("empirical:Q", title="Empirical coverage on holdout", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("alpha:Q"), alt.Tooltip("nominal:Q", format=".0%"),
                 alt.Tooltip("empirical:Q", format=".1%"), alt.Tooltip("mean_set_size:Q", format=".2f")])
    return _style(diag + line, height)


def shap_profiles(df: pd.DataFrame, height=320):
    long = df.melt(id_vars="feature", var_name="cohort", value_name="share")
    sel = alt.selection_point(fields=["cohort"], bind="legend")
    chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("feature:N", sort=None, title=None, axis=alt.Axis(labelAngle=-20, labelLimit=180)),
        xOffset="cohort:N", y=alt.Y("share:Q", title="Share of mean |SHAP|", axis=alt.Axis(format="%")),
        color=alt.Color("cohort:N", scale=alt.Scale(range=PALETTE), legend=alt.Legend(title=None, columns=3)),
        opacity=alt.condition(sel, alt.value(1), alt.value(0.15)),
        tooltip=["feature:N", "cohort:N", alt.Tooltip("share:Q", format=".1%")]).add_params(sel)
    return _style(chart, height)


def stability(df: pd.DataFrame, height=None):
    height = height or 34 * len(df) + 40
    base = alt.Chart(df).encode(y=alt.Y("feature:N", sort=alt.EncodingSortField("full_sample_rank"), title=None,
                                        axis=alt.Axis(labelLimit=260)))
    rng = base.mark_rule(size=6, color="#FBCFD6").encode(x=alt.X("min_rank:Q", title="Importance rank across bootstraps (1 = top)",
                                                               scale=alt.Scale(reverse=False)), x2="max_rank:Q")
    pt = base.mark_point(filled=True, size=140, color=RED).encode(
        x="mean_rank:Q", tooltip=["feature:N", "mean_rank:Q", "rank_variance:Q", "min_rank:Q", "max_rank:Q"])
    return _style(rng + pt, height)
