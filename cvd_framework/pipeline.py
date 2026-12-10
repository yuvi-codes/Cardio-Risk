"""End-to-end orchestration of the seven-layer framework.

    python -m cvd_framework.pipeline                 # all experiments, full grids
    python -m cvd_framework.pipeline --quick         # fast smoke run
    python -m cvd_framework.pipeline --experiments framingham_full --seed 7
"""
from __future__ import annotations

import argparse
import random
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from . import data as D
from . import plots
from .calibration import bootstrap_ci, fixed_calibration, prob_metrics, select_calibration
from .config import EXPERIMENTS, MODELS_DIR, Config, ExperimentSpec, label
from .conformal import (BootstrapRiskRange, VennAbers, conformal_metrics, coverage_curve, fit_conformal,
                        prediction_sets)
from .explain import (PipelineExplainer, compare_profiles, importance_profile, rank_stability,
                      top_contributions)
from .fairness import age_band, fairness_gaps, group_table, youden_threshold
from .models import tune
from .preprocessing import apply_missing_policy, split_calibration, three_way_split
from .tracking import RunTracker

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_NAMES = {"xgboost": "XGBoost", "logistic_regression": "Logistic Regression"}
MIN_EXTERNAL_N = 30


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _round_df(df: pd.DataFrame, nd=4):
    return df.apply(lambda s: s.round(nd) if s.dtype.kind == "f" else s)


def _uncertainty_frame(y, p, threshold, sets, lo, hi, va_lo, va_hi, sex, age):
    y = np.asarray(y).astype(int)
    return pd.DataFrame({
        "y": y, "p": p, "yhat": (p >= threshold).astype(int),
        "covered": sets[np.arange(len(y)), y], "set_size": sets.sum(1),
        "rng_low": lo, "rng_high": hi, "rng_width": hi - lo, "va_width": va_hi - va_lo,
        "sex": np.where(np.asarray(sex) == 1, "male", "female"), "age_band": age,
    })


def _interval_summary(p, lo, hi) -> dict:
    w = hi - lo
    return {"mean_width": round(float(w.mean()), 4), "median_width": round(float(np.median(w)), 4),
            "p90_width": round(float(np.percentile(w, 90)), 4),
            "frac_point_inside_interval": round(float(((p >= lo - 1e-9) & (p <= hi + 1e-9)).mean()), 4)}


def standardised_mean_difference(a: pd.Series, b: pd.Series) -> float:
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((b.mean() - a.mean()) / s) if s > 0 else 0.0


# =====================================================================
def run_experiment(spec: ExperimentSpec, cfg: Config, tracker: RunTracker) -> dict:
    t0 = time.time()
    log(f"=== {spec.title}")
    P = lambda name: tracker.fig_path(f"{spec.name}__{name}")  # noqa: E731
    cols = spec.raw_inputs
    res: dict = {"spec": spec.to_dict(), "figures": {}}

    # ---------------- L1/L2: data, missing policy, three-way split
    raw = D.load(spec.dataset)
    df, miss = apply_missing_policy(raw[cols + ["target"]].copy(), cols, cfg.impute_threshold)
    train, cal, hold = three_way_split(df, cfg)
    cal_fit, conf = split_calibration(cal, cfg)
    X, Y = (lambda d: d[cols]), (lambda d: d["target"].values.astype(int))
    res["data"] = {
        "source": D.DATASET_TITLES.get(spec.dataset, spec.dataset), "missing_policy": miss,
        "splits": {n: {"n": len(d), "prevalence": round(float(d["target"].mean()), 4)}
                   for n, d in [("train", train), ("calibration", cal), ("calibration_fit", cal_fit),
                                ("conformal", conf), ("holdout", hold)]},
        "conformal_mode": cfg.conformal_mode,
    }
    log(f"data: {miss['rows_after']} rows after missing policy (deleted {miss['rows_deleted']}, "
        f"imputed {miss['imputed_columns']}); train/cal/holdout = {len(train)}/{len(cal)}/{len(hold)}")
    sex_h = hold[spec.sex_col].values
    age_h = age_band(hold["age"].values, cfg.age_bands)

    # ---------------- L3-L5 for both models
    fitted = {}
    res["models"] = {}
    for kind in ("xgboost", "logistic_regression"):
        name = MODEL_NAMES[kind]
        pipe, search = tune(kind, spec, X(train), Y(train), cfg)
        log(f"{name}: CV {cfg.grid_scoring}={search['cv_best_score']} best={search['best_params']}")
        calibrated, cal_info = select_calibration(pipe, X(cal_fit), Y(cal_fit), cfg.seed)
        variants = {m: fixed_calibration(pipe, m, X(cal_fit), Y(cal_fit)) for m in ("raw", "platt", "isotonic")}
        hold_metrics = {m: prob_metrics(Y(hold), v.predict_proba(X(hold))[:, 1]) for m, v in variants.items()}
        p_raw = variants["raw"].predict_proba(X(hold))[:, 1]
        p = calibrated.predict_proba(X(hold))[:, 1]
        hold_metrics["raw"].update(bootstrap_ci(Y(hold), p_raw, cfg.n_bootstrap, cfg.seed))
        hold_metrics["calibrated"] = {**prob_metrics(Y(hold), p),
                                      **bootstrap_ci(Y(hold), p, cfg.n_bootstrap, cfg.seed)}
        log(f"{name}: calibration -> {cal_info['chosen']} | holdout AUC {hold_metrics['calibrated']['auc']} "
            f"Brier raw {hold_metrics['raw']['brier']} -> {hold_metrics['calibrated']['brier']}, "
            f"ECE {hold_metrics['raw']['ece']} -> {hold_metrics['calibrated']['ece']}")
        plots.reliability({f"{name} raw": (Y(hold), p_raw),
                           f"{name} Platt": (Y(hold), variants["platt"].predict_proba(X(hold))[:, 1]),
                           f"{name} isotonic": (Y(hold), variants["isotonic"].predict_proba(X(hold))[:, 1])},
                          f"{name} - calibration on holdout", P(f"reliability_{kind}"))

        threshold = youden_threshold(Y(cal_fit), calibrated.predict_proba(X(cal_fit))[:, 1])
        mapie = fit_conformal(calibrated, X(conf), Y(conf), cfg.alpha)
        sets = prediction_sets(mapie, X(hold))
        cm = conformal_metrics(sets, Y(hold))
        # Venn-Abers uses the raw (untied) base scores of the SAME partition the
        # calibrator was fitted on, so the isotonic point estimate lies in [p0, p1]
        va = VennAbers().fit(calibrated.raw_proba(X(cal_fit)), Y(cal_fit))
        va_lo, va_hi, _ = va.predict_interval(p_raw)
        rr = BootstrapRiskRange(cfg.n_range_members, 1 - cfg.alpha, cfg.seed).fit(
            pipe, cal_info["chosen"], X(train), Y(train), X(cal_fit), Y(cal_fit))
        lo, hi = rr.predict_interval(X(hold))
        log(f"{name}: conformal coverage {cm['coverage']} (target >= {1 - cfg.alpha}), "
            f"mean set size {cm['mean_set_size']}, risk-range mean width {np.mean(hi - lo):.4f} "
            f"(point inside {np.mean((p >= lo) & (p <= hi)):.1%}), Venn-Abers width {np.mean(va_hi - va_lo):.4f}")

        frame = _uncertainty_frame(Y(hold), p, threshold, sets, lo, hi, va_lo, va_hi, sex_h, age_h)
        fair = {}
        for g in ("sex", "age_band"):
            fair[g] = {"table": _round_df(group_table(frame, g)),
                       "gaps": fairness_gaps(frame, g, n_boot=200, seed=cfg.seed)}
            tracker.save_table(f"{spec.name}__fairness_{kind}_{g}", fair[g]["table"])
        plots.fairness_panel(frame, ["sex", "age_band"], {g: fair[g]["table"] for g in fair},
                             f"{name} - fairness on holdout (threshold {threshold:.3f})", P(f"fairness_{kind}"))

        res["models"][kind] = {
            "grid_search": search, "calibration": cal_info, "holdout": hold_metrics,
            "decision_threshold": round(threshold, 4), "conformal": cm,
            "risk_range": _interval_summary(p, lo, hi),
            "venn_abers": _interval_summary(p, va_lo, va_hi),
            "fairness": {g: {"table": fair[g]["table"].to_dict("records"), "gaps": fair[g]["gaps"]}
                         for g in fair},
        }
        fitted[kind] = {"pipe": pipe, "calibrated": calibrated, "mapie": mapie, "va": va, "rr": rr,
                        "threshold": threshold, "frame": frame, "p": p, "p_raw": p_raw}

    # model comparison figure + coverage validity curve (primary model)
    plots.roc({MODEL_NAMES[k]: (Y(hold), fitted[k]["p"], res["models"][k]["holdout"]["calibrated"]["auc"])
               for k in fitted}, f"ROC - {D.DATASET_TITLES[spec.dataset]} holdout", P("roc_holdout"))
    plots.reliability({f"{MODEL_NAMES[k]} calibrated": (Y(hold), fitted[k]["p"]) for k in fitted},
                      "Calibrated models - holdout", P("reliability_calibrated_both"))
    curve = coverage_curve(fitted["xgboost"]["calibrated"], X(conf), Y(conf), X(hold), Y(hold),
                           np.round(np.arange(0.05, 0.40, 0.05), 2))
    res["coverage_curve"] = curve
    plots.coverage(curve, "Conformal validity - XGBoost (holdout)", P("coverage_curve"))

    # ---------------- L6: SHAP on the primary model
    xgb = fitted["xgboost"]
    explainer = PipelineExplainer(xgb["pipe"])
    ex_hold = explainer(X(hold))
    plots.shap_beeswarm(ex_hold, f"SHAP - {D.DATASET_TITLES[spec.dataset]} holdout", P("shap_beeswarm_holdout"))
    table, R, stab = rank_stability(ex_hold, cfg.n_shap_bootstrap, cfg.shap_top_k, cfg.seed)
    tracker.save_table(f"{spec.name}__shap_stability", _round_df(table))
    plots.stability(R, stab["top_features"], f"SHAP rank stability ({cfg.n_shap_bootstrap} bootstraps)",
                    P("shap_stability"))
    res["shap"] = {"stability": stab, "stability_table": _round_df(table).reset_index()
                   .rename(columns={"index": "feature"}).to_dict("records")}
    log(f"SHAP stability: top-{cfg.shap_top_k} {stab['top_features']} mean rank var "
        f"{stab['mean_top_k_rank_variance']} ({stab['verdict']})")

    fr = xgb["frame"]
    reps = {
        "highest_risk": int(np.argmax(fr["p"])), "lowest_risk": int(np.argmin(fr["p"])),
        "near_threshold": int(np.argmin(np.abs(fr["p"] - xgb["threshold"]))),
        "widest_interval": int(np.argmax(fr["rng_width"])),
    }
    res["representative_patients"] = {}
    for tag, i in reps.items():
        plots.shap_waterfall(ex_hold[i], f"{tag.replace('_', ' ')}: risk {fr['p'].iloc[i]:.1%} "
                             f"(range {fr['rng_low'].iloc[i]:.1%}-{fr['rng_high'].iloc[i]:.1%}), "
                             f"outcome={fr['y'].iloc[i]}", P(f"waterfall_{tag}"))
        res["representative_patients"][tag] = {
            "risk": round(float(fr["p"].iloc[i]), 4), "range_low": round(float(fr["rng_low"].iloc[i]), 4),
            "range_high": round(float(fr["rng_high"].iloc[i]), 4), "outcome": int(fr["y"].iloc[i]),
            "top_contributions": [(n, round(v, 3), round(s, 4)) for n, v, s in top_contributions(ex_hold[i])],
        }

    # ---------------- frozen cross-dataset transfer
    profiles = {f"{D.DATASET_TITLES[spec.dataset]} holdout": importance_profile(ex_hold)}
    res["external"] = {}
    harmonised = spec.dataset == "framingham_harmonised"
    dev_raw = raw
    for ext in spec.externals:
        title = D.DATASET_TITLES[ext]
        try:
            ext_raw = D.load(ext)
        except D.DatasetMissing as e:
            res["external"][ext] = {"status": "skipped", "reason": f"file not available ({e})"}
            log(f"external {ext}: skipped (file not present)")
            continue
        if not harmonised and spec.dataset != "framingham":
            ov = D.row_overlap(dev_raw, ext_raw, D.UCI_COLS[:13])
            if ov > 0.5:
                res["external"][ext] = {"status": "excluded", "reason": (
                    f"{ov:.0%} of {title} records are verbatim copies of {D.DATASET_TITLES[spec.dataset]} "
                    "records used for training - not an independent external set (data leakage).")}
                log(f"external {ext}: EXCLUDED - {ov:.0%} row overlap with development data")
                continue
        ext_df = D.harmonise_uci(ext_raw) if harmonised else ext_raw
        n0 = len(ext_df)
        ext_df = ext_df.dropna(subset=["target", "age", "sex"]).reset_index(drop=True)
        complete = ext_df.dropna(subset=cols).reset_index(drop=True)
        imputed = {}
        if len(complete) >= MIN_EXTERNAL_N and complete["target"].nunique() == 2:
            mode, ext_df = "listwise deletion", complete
        else:
            # Too few complete records: score every patient as a deployed frozen
            # model would, filling missing inputs with the TRAINING-partition
            # medians already stored in the pipeline (nothing is refitted).
            imputed = {c: round(float(ext_df[c].isna().mean()), 3) for c in cols if ext_df[c].isna().any()}
            fully_missing = [c for c, v in imputed.items() if v == 1.0]
            if len(ext_df) < MIN_EXTERNAL_N or ext_df["target"].nunique() < 2:
                res["external"][ext] = {"status": "skipped", "reason": f"only {len(ext_df)} usable records"}
                log(f"external {ext}: skipped")
                continue
            mode = "frozen train-median imputation" + (f" ({', '.join(fully_missing)} never recorded)"
                                                       if fully_missing else "")
        out = {"status": "evaluated", "n_raw": n0, "n_complete": len(ext_df), "missing_handling": mode,
               "missing_fraction": imputed, "models": {}}
        if imputed:
            log(f"external {ext}: only {len(complete)} complete rows -> {mode}; missing {imputed}")
        Xe, ye = X(ext_df), Y(ext_df)
        for kind, f in fitted.items():
            pe_raw = f["pipe"].predict_proba(Xe)[:, 1]
            pe = f["calibrated"].predict_proba(Xe)[:, 1]
            sets = prediction_sets(f["mapie"], Xe)
            va_lo, va_hi, _ = f["va"].predict_interval(pe_raw)
            lo, hi = f["rr"].predict_interval(Xe)
            m = {"raw": prob_metrics(ye, pe_raw),
                 "calibrated": {**prob_metrics(ye, pe), **bootstrap_ci(ye, pe, cfg.n_bootstrap, cfg.seed)},
                 "conformal": conformal_metrics(sets, ye), "risk_range": _interval_summary(pe, lo, hi),
                 "venn_abers": _interval_summary(pe, va_lo, va_hi)}
            frame = _uncertainty_frame(ye, pe, f["threshold"], sets, lo, hi, va_lo, va_hi, ext_df["sex"].values,
                                       age_band(ext_df["age"].values, cfg.age_bands))
            m["fairness_sex"] = _round_df(group_table(frame, "sex")).to_dict("records")
            out["models"][kind] = m
            f.setdefault("ext_probs", {})[ext] = (ye, pe)
        out["feature_shift_smd"] = {c: round(standardised_mean_difference(train[c], ext_df[c]), 3) for c in cols}
        ex_ext = explainer(Xe)
        profiles[f"{title} (frozen)"] = importance_profile(ex_ext)
        plots.shap_beeswarm(ex_ext, f"SHAP - {title} (frozen model)", P(f"shap_beeswarm_{ext}"))
        xm = out["models"]["xgboost"]
        log(f"external {ext}: n={len(ext_df)} AUC {xm['calibrated']['auc']} Brier {xm['calibrated']['brier']} "
            f"ECE {xm['calibrated']['ece']} O/E {xm['calibrated']['o_e_ratio']} "
            f"conformal coverage {xm['conformal']['coverage']}")
        res["external"][ext] = out

    evaluated = [e for e, v in res["external"].items() if v.get("status") == "evaluated"]
    if evaluated:
        names = list(profiles)
        comp = compare_profiles(profiles)
        tracker.save_table(f"{spec.name}__shap_cross_dataset", _round_df(comp))
        plots.profile_compare(comp[names], names, "Cross-dataset SHAP attribution profiles", P("shap_cross_dataset"))
        shift_cols = [c for c in comp.columns if c.startswith("shift_")]
        mean_abs_shift = comp[shift_cols].abs().mean(axis=1).sort_values(ascending=False)
        res["shap"]["cross_dataset"] = _round_df(comp).reset_index().rename(columns={"index": "feature"}).to_dict("records")
        res["shap"]["generalisation_driver"] = {
            "feature": mean_abs_shift.index[0], "mean_abs_attribution_shift": round(float(mean_abs_shift.iloc[0]), 4),
            "ranking": {k: round(float(v), 4) for k, v in mean_abs_shift.items()},
        }
        log(f"named generalisation-failure driver: {mean_abs_shift.index[0]}")
        curves = {f"{D.DATASET_TITLES[spec.dataset]} holdout": (Y(hold), xgb["p"])}
        curves.update({f"{D.DATASET_TITLES[e]} (frozen)": xgb["ext_probs"][e] for e in evaluated})
        plots.reliability(curves, "Frozen XGBoost - calibration across cohorts", P("reliability_cross_dataset"))
        plots.roc({k: (y, p, prob_metrics(y, p)["auc"]) for k, (y, p) in curves.items()},
                  "Frozen XGBoost - discrimination across cohorts", P("roc_cross_dataset"))

    res["figures"] = sorted(str(p.name) for p in tracker.fig_dir.glob(f"{spec.name}__*.png"))
    res["runtime_s"] = round(time.time() - t0, 1)

    # ---------------- persist deployable bundle
    stats = df[cols].describe().T[["min", "50%", "max"]].rename(columns={"50%": "median"})
    bundle = {
        "spec": spec.to_dict(), "config": cfg.to_dict(), "run_id": tracker.run_id,
        "raw_inputs": cols, "input_stats": stats.to_dict("index"),
        "models": {k: {"pipe": f["pipe"], "calibrated": f["calibrated"], "mapie": f["mapie"],
                       "venn_abers": f["va"], "risk_range": f["rr"], "threshold": f["threshold"]} for k, f in fitted.items()},
        "summary": {k: {"holdout": res["models"][k]["holdout"]["calibrated"],
                        "conformal": res["models"][k]["conformal"],
                        "calibration": res["models"][k]["calibration"]} for k in fitted},
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / f"{spec.name}.joblib")
    log(f"saved models/{spec.name}.joblib ({res['runtime_s']} s)")
    return res


def data_audit() -> dict:
    """Cross-dataset integrity checks performed before modelling."""
    audit = {"datasets": {}, "overlaps": {}}
    loaded = {}
    for name in ["framingham", "cleveland", "statlog"] + list(D.UCI_FILES)[1:]:
        try:
            d = D.load(name)
        except D.DatasetMissing:
            audit["datasets"][name] = {"present": False, "source": D.SOURCES[name]}
            continue
        loaded[name] = d
        audit["datasets"][name] = {"present": True, "rows": len(d), "columns": d.shape[1],
                                   "prevalence": round(float(d["target"].mean()), 4),
                                   "rows_with_missing": int(d.isna().any(axis=1).sum()),
                                   "source": D.SOURCES[name]}
    uci = [n for n in loaded if n != "framingham"]
    for i, a in enumerate(uci):
        for b in uci[i + 1:]:
            ov = D.row_overlap(loaded[a], loaded[b], D.UCI_COLS[:13])
            if ov > 0:
                audit["overlaps"][f"{b} in {a}"] = round(ov, 4)
    return audit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="small grids / bootstraps (smoke test)")
    ap.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument("--conformal-mode", choices=["split", "shared"], default="split")
    args = ap.parse_args(argv)

    cfg = Config(seed=args.seed, quick=args.quick, conformal_mode=args.conformal_mode)
    if args.quick:
        cfg.n_bootstrap = 50
        cfg.n_range_members = 10
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    tracker = RunTracker(cfg.seed, tag="quick" if args.quick else "")
    tracker.log_params(config=cfg.to_dict(), experiments=args.experiments)
    log(f"run {tracker.run_id} -> {tracker.dir}")

    audit = data_audit()
    tracker.log_metrics("data_audit", audit)
    for k, v in audit["overlaps"].items():
        log(f"DATA AUDIT: {v:.0%} of rows of '{k}' are verbatim duplicates")

    results = {}
    for name in args.experiments:
        results[name] = run_experiment(EXPERIMENTS[name], cfg, tracker)
        tracker.log_metrics(name, results[name])

    from .report import write_report
    path = write_report(results, audit, cfg, tracker)
    primary = results.get("framingham_full") or next(iter(results.values()))
    h = primary["models"]["xgboost"]
    tracker.finish({"quick": cfg.quick, "experiments": " ".join(args.experiments),
                    "primary_auc": h["holdout"]["calibrated"]["auc"],
                    "primary_brier": h["holdout"]["calibrated"]["brier"],
                    "primary_coverage": h["conformal"]["coverage"]})
    log(f"done. report: {path}")
    return results


if __name__ == "__main__":
    main()
