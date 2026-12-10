"""Markdown report generation (runs/<id>/REPORT.md and reports/REPORT.md)."""
from __future__ import annotations

import os

import pandas as pd

from .config import EXPERIMENTS, REPORTS_DIR
from .data import DATASET_TITLES

MODEL_NAMES = {"xgboost": "XGBoost", "logistic_regression": "Logistic Regression"}


def md_table(rows, cols=None, fmt=None) -> str:
    df = pd.DataFrame(rows)
    if df.empty:
        return "_(none)_\n"
    cols = cols or list(df.columns)
    df = df[cols]

    def f(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "-"
        if isinstance(v, float):
            return f"{v:.4g}" if fmt is None else fmt.format(v)
        if isinstance(v, list):
            return "[" + ", ".join(f(x) for x in v) + "]"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def ci(m, key):
    c = m.get(f"{key}_ci95")
    return f"{m[key]:.3f} [{c[0]:.3f}, {c[1]:.3f}]" if c else f"{m[key]:.3f}"


def write_report(results: dict, audit: dict, cfg, tracker) -> str:
    fig_rel_run = "figures"
    fig_rel_reports = os.path.relpath(tracker.fig_dir, REPORTS_DIR).replace("\\", "/")
    body = _build(results, audit, cfg, tracker)
    (tracker.dir / "REPORT.md").write_text(body.replace("{FIG}", fig_rel_run), encoding="utf-8")
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / "REPORT.md"
    out.write_text(body.replace("{FIG}", fig_rel_reports), encoding="utf-8")
    return str(out)


def _img(name, caption):
    return f"![{caption}]({{FIG}}/{name})\n\n"


def _build(results, audit, cfg, tracker) -> str:
    L = []
    L.append("# Fairness-Aware, Uncertainty-Quantified CVD Risk Prediction - Results\n")
    L.append(f"Run `{tracker.run_id}` - seed {cfg.seed} - conformal mode `{cfg.conformal_mode}` - "
             f"alpha {cfg.alpha}{' - QUICK MODE (reduced grids)' if cfg.quick else ''}\n")
    L.append("_Generated automatically by `python -m cvd_framework.pipeline`. Decision-support research "
             "prototype - not a medical device._\n")

    # ---------------- audit
    L.append("## 1. Data audit\n")
    rows = [{"dataset": DATASET_TITLES.get(k, k), **({kk: vv for kk, vv in v.items() if kk != "source"})}
            for k, v in audit["datasets"].items()]
    L.append(md_table(rows))
    if audit["overlaps"]:
        L.append("\n**Integrity finding:** " + "; ".join(
            f"{v:.0%} of rows of *{k.split(' in ')[0]}* are verbatim duplicates of *{k.split(' in ')[1]}*"
            for k, v in audit["overlaps"].items()) +
            ". Statlog (Heart) is therefore a subset of Cleveland, not an independent population; "
            "results on it cannot corroborate Cleveland results as an independent second external "
            "cohort (paper Section III-B). Hungarian / Switzerland / VA Long Beach are genuinely "
            "independent UCI cohorts with the same 13 attributes.\n")

    for name, r in results.items():
        spec = EXPERIMENTS[name]
        L.append(f"\n## {spec.title}\n")
        L.append(f"{spec.description}\n")
        d = r["data"]
        mp = d["missing_policy"]
        L.append(f"**Data.** {d['source']}: {mp['rows_before']} rows -> {mp['rows_after']} after listwise "
                 f"deletion on {mp['listwise_columns'] or 'no columns'}; median-imputed (train-fitted): "
                 f"{mp['imputed_columns'] or 'none'}. Features: `{', '.join(spec.model_features)}`.\n")
        L.append(md_table([{"partition": k, **v} for k, v in d["splits"].items()]))

        # models
        L.append("\n### Discrimination and calibration (holdout)\n")
        rows = []
        for k, m in r["models"].items():
            h = m["holdout"]
            for variant in ("raw", "platt", "isotonic", "calibrated"):
                x = h[variant]
                rows.append({"model": MODEL_NAMES[k],
                             "probabilities": variant + (f" ({m['calibration']['chosen']})" if variant == "calibrated" else ""),
                             "AUC": ci(x, "auc") if variant in ("raw", "calibrated") else x["auc"],
                             "Brier": ci(x, "brier") if variant in ("raw", "calibrated") else x["brier"],
                             "ECE": x["ece"], "O/E": x["o_e_ratio"], "cal. slope": x["calibration_slope"]})
        L.append(md_table(rows))
        L.append("\nCalibration method selection (5-fold out-of-fold Brier on the calibration partition):\n\n")
        L.append(md_table([{"model": MODEL_NAMES[k], **m["calibration"]["brier_cv"], "chosen": m["calibration"]["chosen"],
                            "CV AUC (train)": m["grid_search"]["cv_best_score"],
                            "best params": str(m["grid_search"]["best_params"])} for k, m in r["models"].items()]))
        L.append(_img(f"{name}__reliability_xgboost.png", "XGBoost reliability"))
        L.append(_img(f"{name}__reliability_logistic_regression.png", "LR reliability"))
        L.append(_img(f"{name}__roc_holdout.png", "ROC"))

        # conformal
        L.append(f"\n### Uncertainty quantification (alpha = {cfg.alpha})\n")
        rows = []
        for k, m in r["models"].items():
            rows.append({"model": MODEL_NAMES[k], **m["conformal"],
                         "range mean width": m["risk_range"]["mean_width"],
                         "range p90 width": m["risk_range"]["p90_width"],
                         "point in range": m["risk_range"]["frac_point_inside_interval"],
                         "VA mean width": m["venn_abers"]["mean_width"]})
        L.append(md_table(rows))
        L.append("\nCoverage at several alphas (XGBoost) - the guarantee holds if empirical >= nominal "
                 "(up to finite-sample noise):\n\n")
        L.append(md_table(r["coverage_curve"]))
        L.append(_img(f"{name}__coverage_curve.png", "coverage"))

        # fairness
        L.append("\n### Fairness: unequal accuracy *and* unequal confidence\n")
        for k, m in r["models"].items():
            L.append(f"\n**{MODEL_NAMES[k]}** (decision threshold {m['decision_threshold']}, Youden J on calibration partition)\n\n")
            for g, fg in m["fairness"].items():
                L.append(f"_By {g}_\n\n")
                L.append(md_table(fg["table"], ["group", "n", "prevalence", "auc", "TPR", "FPR", "coverage",
                                                "ambiguous_rate", "mean_range_width", "mean_va_width"]))
                gp = fg["gaps"]
                L.append("\nGaps (95% bootstrap CI): " + "; ".join(
                    f"{kk.replace('_', ' ')} {vv['value']} {vv['ci95']}" for kk, vv in gp.items()
                    if isinstance(vv, dict) and "value" in vv) +
                    f". Risk-range width difference: {gp['range_width_difference_test']['test']} "
                    f"p = {gp['range_width_difference_test']['p_value']}.\n\n")
            L.append(_img(f"{name}__fairness_{k}.png", "fairness"))

        # SHAP
        s = r["shap"]
        L.append("\n### Explainability (SHAP)\n")
        L.append(_img(f"{name}__shap_beeswarm_holdout.png", "SHAP holdout"))
        st = s["stability"]
        L.append(f"**Stability** over {cfg.n_shap_bootstrap} bootstrap resamples: top-{cfg.shap_top_k} = "
                 f"{', '.join(st['top_features'])}; mean rank variance {st['mean_top_k_rank_variance']}; "
                 f"same top-{cfg.shap_top_k} set in {st['frac_resamples_same_top_k_set']:.0%} of resamples "
                 f"-> **{st['verdict']}**.\n\n")
        L.append(md_table(s["stability_table"][:10], ["feature", "full_sample_rank", "mean_rank", "rank_variance",
                                                      "min_rank", "max_rank"]))
        L.append(_img(f"{name}__shap_stability.png", "stability"))
        L.append("\n**Representative patients** (local explanations):\n\n")
        for tag, p in r["representative_patients"].items():
            top = "; ".join(f"{n}={v} ({'+' if sv > 0 else ''}{sv})" for n, v, sv in p["top_contributions"][:4])
            L.append(f"- *{tag.replace('_', ' ')}*: risk {p['risk']:.1%} (90% range {p['range_low']:.1%}-"
                     f"{p['range_high']:.1%}), outcome {p['outcome']}. Drivers: {top}\n")
        L.append("\n" + "".join(_img(f"{name}__waterfall_{t}.png", t) for t in r["representative_patients"]))

        # external
        if r["external"]:
            L.append("\n### Frozen cross-dataset transfer (no retraining, no recalibration)\n")
            rows = []
            for e, v in r["external"].items():
                if v["status"] != "evaluated":
                    rows.append({"cohort": DATASET_TITLES[e], "status": v["status"], "detail": v["reason"]})
            if rows:
                L.append(md_table(rows))
            rows = []
            hx = r["models"]["xgboost"]
            rows.append({"cohort": "Development holdout", "n": hx["holdout"]["calibrated"]["n"],
                         "prevalence": hx["holdout"]["calibrated"]["prevalence"],
                         "AUC": ci(hx["holdout"]["calibrated"], "auc"),
                         "Brier": hx["holdout"]["calibrated"]["brier"], "ECE": hx["holdout"]["calibrated"]["ece"],
                         "O/E": hx["holdout"]["calibrated"]["o_e_ratio"],
                         "conformal coverage": hx["conformal"]["coverage"],
                         "range width": hx["risk_range"]["mean_width"]})
            for e, v in r["external"].items():
                if v["status"] == "evaluated":
                    x = v["models"]["xgboost"]
                    rows.append({"cohort": DATASET_TITLES[e], "n": v["n_complete"],
                                 "prevalence": x["calibrated"]["prevalence"], "AUC": ci(x["calibrated"], "auc"),
                                 "Brier": x["calibrated"]["brier"], "ECE": x["calibrated"]["ece"],
                                 "O/E": x["calibrated"]["o_e_ratio"], "conformal coverage": x["conformal"]["coverage"],
                                 "range width": x["risk_range"]["mean_width"],
                                 "missing data": v.get("missing_handling", "listwise deletion")})
            if len(rows) > 1:
                L.append("\nFrozen calibrated XGBoost:\n\n" + md_table(rows))
                imp = {DATASET_TITLES[e]: v["missing_fraction"] for e, v in r["external"].items()
                       if v["status"] == "evaluated" and v.get("missing_fraction")}
                if imp:
                    L.append("\nFraction of missing values filled with frozen training medians "
                             "(results on these cohorts measure deployment under incomplete data, "
                             "not the model at full information):\n\n" +
                             md_table([{"cohort": k, **vv} for k, vv in imp.items()]))
                lr_rows = [{"cohort": DATASET_TITLES[e], "LR AUC": v["models"]["logistic_regression"]["calibrated"]["auc"],
                            "LR Brier": v["models"]["logistic_regression"]["calibrated"]["brier"],
                            "LR coverage": v["models"]["logistic_regression"]["conformal"]["coverage"]}
                           for e, v in r["external"].items() if v["status"] == "evaluated"]
                L.append("\nFrozen calibrated Logistic Regression:\n\n" + md_table(lr_rows))
                L.append("\nCovariate shift (standardised mean difference vs. development training data):\n\n")
                L.append(md_table([{"cohort": DATASET_TITLES[e], **v["feature_shift_smd"]}
                                   for e, v in r["external"].items() if v["status"] == "evaluated"]))
                gd = s.get("generalisation_driver")
                if gd:
                    L.append(f"\n**Named driver of generalisation failure (largest SHAP attribution shift):** "
                             f"`{gd['feature']}` (mean |shift| in attribution share {gd['mean_abs_attribution_shift']}).\n\n")
                    L.append(md_table(s["cross_dataset"]))
                L.append(_img(f"{name}__shap_cross_dataset.png", "cross-dataset SHAP"))
                L.append(_img(f"{name}__reliability_cross_dataset.png", "cross-dataset reliability"))
                L.append(_img(f"{name}__roc_cross_dataset.png", "cross-dataset ROC"))
        L.append(f"\n_Runtime: {r['runtime_s']} s_\n")
    return "\n".join(L)
