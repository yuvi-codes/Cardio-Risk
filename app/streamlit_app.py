"""Layer 7 - role-specific, interactive risk output (clinician / patient / researcher).

    python -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import charts  # noqa: E402
import ui  # noqa: E402
from cvd_framework import data as D  # noqa: E402
from cvd_framework.config import EXPERIMENTS, MODELS_DIR, RUNS_DIR, Config  # noqa: E402
from cvd_framework.explain import plain_language  # noqa: E402
from cvd_framework.fairness import age_band, group_order  # noqa: E402
from cvd_framework.lrs import LRS_COMPONENTS, lifestyle_risk_score, normalise_component  # noqa: E402
from cvd_framework.predict import RiskPredictor  # noqa: E402
from cvd_framework.preprocessing import apply_missing_policy, three_way_split  # noqa: E402

st.set_page_config(page_title="CardioRisk · reliability-aware CVD prediction", page_icon="❤️", layout="wide")
ui.inject()

DISCLAIMER = ("Research prototype for decision support only - not a diagnostic device and not validated for "
              "clinical use. Trained on the public, de-identified Framingham teaching dataset.")
MODEL_NAMES = {"xgboost": "XGBoost", "logistic_regression": "Logistic Regression"}


# ================================================================== loading (cached)
@st.cache_resource(show_spinner="Loading model...")
def load_predictor():
    return RiskPredictor.load("framingham_full")


@st.cache_resource
def load_bundle(exp: str):
    p = MODELS_DIR / f"{exp}.joblib"
    return joblib.load(p) if p.exists() else None


@st.cache_data
def load_metrics(run_id: str):
    p = RUNS_DIR / run_id / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner="Re-scoring the untouched holdout...")
def holdout_scores(exp: str, run_id: str) -> pd.DataFrame:
    """Deterministically rebuild the experiment's holdout partition (same seed and
    split code as the pipeline) and score it with the saved models."""
    b = load_bundle(exp)
    spec, cfg = EXPERIMENTS[exp], Config(**{**b["config"], "age_bands": tuple(b["config"]["age_bands"])})
    cols = b["raw_inputs"]
    df, _ = apply_missing_policy(D.load(spec.dataset)[cols + ["target"]].copy(), cols, cfg.impute_threshold)
    _, _, hold = three_way_split(df, cfg)
    out = pd.DataFrame({"y": hold["target"].values})
    for k, m in b["models"].items():
        out[k] = m["calibrated"].predict_proba(hold[cols])[:, 1]
    return out


@st.cache_data(show_spinner="Scoring external cohorts with the frozen model...")
def external_scores(exp: str, run_id: str, statuses: tuple) -> dict:
    b = load_bundle(exp)
    spec, cols = EXPERIMENTS[exp], b["raw_inputs"]
    out = {}
    for ext in dict(statuses):
        if dict(statuses)[ext] != "evaluated":
            continue
        raw = D.load(ext)
        df = D.harmonise_uci(raw) if spec.dataset == "framingham_harmonised" else raw
        df = df.dropna(subset=["target", "age", "sex"])
        comp = df.dropna(subset=cols)
        df = comp if len(comp) >= 30 and comp["target"].nunique() == 2 else df
        out[ext] = (df["target"].values, b["models"]["xgboost"]["calibrated"].predict_proba(df[cols])[:, 1])
    return out


try:
    rp = load_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.code("python -m cvd_framework.pipeline", language="bash")
    st.stop()

run_id = rp.bundle["run_id"]
metrics = load_metrics(run_id)
summ = rp.bundle["summary"]["xgboost"]
alpha = rp.bundle["config"]["alpha"]

# ================================================================== inputs + presets
PRESETS = {
    "45-year-old woman, healthy profile": dict(age=45, sex="Female", smoker=False, cigs=0, years=0, sbp=118.0, dbp=76.0,
                                               chol=205.0, glu=80.0, bmi=23.5, hr=72.0, hyp=False, bpm=False, dia=False, stroke=False),
    "58-year-old man, smoker with hypertension": dict(age=58, sex="Male", smoker=True, cigs=20, years=35, sbp=158.0, dbp=96.0,
                                                      chol=255.0, glu=88.0, bmi=28.5, hr=80.0, hyp=True, bpm=False, dia=False, stroke=False),
    "67-year-old woman with diabetes": dict(age=67, sex="Female", smoker=False, cigs=0, years=0, sbp=148.0, dbp=84.0,
                                            chol=270.0, glu=165.0, bmi=31.0, hr=78.0, hyp=True, bpm=True, dia=True, stroke=False),
    "39-year-old man, light smoker": dict(age=39, sex="Male", smoker=True, cigs=8, years=15, sbp=124.0, dbp=80.0,
                                          chol=215.0, glu=76.0, bmi=25.8, hr=70.0, hyp=False, bpm=False, dia=False, stroke=False),
}
LIFESTYLE_DEFAULTS = dict(slp=0.7, act=10.0, sed=8.0, alc=4.0)


def apply_preset():
    name = st.session_state["preset"]
    if name in PRESETS:
        for k, v in PRESETS[name].items():
            st.session_state[f"in_{k}"] = v


_DEFAULTS = {**PRESETS["58-year-old man, smoker with hypertension"], **LIFESTYLE_DEFAULTS}
if "preset" not in st.session_state:
    st.session_state["preset"] = "58-year-old man, smoker with hypertension"
# Streamlit discards a widget's value when that widget is not drawn on a rerun
# (e.g. lifestyle sliders on the clinician page, cigarette inputs for non-smokers).
# Re-assigning the keys every run hands ownership to session state so they persist.
for _k, _v in _DEFAULTS.items():
    st.session_state[f"in_{_k}"] = st.session_state.get(f"in_{_k}", _v)


def input_panel(show_lifestyle: bool):
    st.selectbox("Load an example patient", ["Custom"] + list(PRESETS), key="preset", on_change=apply_preset)
    with st.container(border=True):
        st.markdown("**👤 Demographics**")
        st.slider("Age (years)", 30, 80, key="in_age")
        st.radio("Sex", ["Female", "Male"], key="in_sex", horizontal=True)
    with st.container(border=True):
        st.markdown("**🩺 Measurements**")
        c1, c2 = st.columns(2)
        c1.number_input("Systolic BP (mmHg)", 80.0, 260.0, step=2.0, key="in_sbp")
        c2.number_input("Diastolic BP (mmHg)", 40.0, 150.0, step=2.0, key="in_dbp")
        c1.number_input("Total cholesterol (mg/dL)", 100.0, 600.0, step=5.0, key="in_chol")
        c2.number_input("Glucose (mg/dL)", 40.0, 400.0, step=2.0, key="in_glu")
        c1.number_input("BMI (kg/m²)", 15.0, 60.0, step=0.5, key="in_bmi")
        c2.number_input("Resting heart rate", 40.0, 150.0, step=1.0, key="in_hr")
    with st.container(border=True):
        st.markdown("**📋 History & smoking**")
        st.toggle("Hypertension", key="in_hyp")
        st.toggle("On blood-pressure medication", key="in_bpm")
        st.toggle("Diabetes", key="in_dia")
        st.toggle("Previous stroke", key="in_stroke")
        st.toggle("Current smoker", key="in_smoker")
        if st.session_state["in_smoker"]:
            c1, c2 = st.columns(2)
            c1.number_input("Cigarettes / day", 0, 80, key="in_cigs")
            c2.number_input("Years smoked", 0, 70, key="in_years")
    if show_lifestyle:
        with st.container(border=True):
            st.markdown("**🌙 Lifestyle** <span style='color:#6B7280;font-size:.8rem'>(Lifestyle Risk Score)</span>",
                        unsafe_allow_html=True)
            st.slider("Sleep irregularity: SD of nightly sleep (h)", 0.0, 3.0, step=0.1, key="in_slp")
            st.slider("Physical activity (MET-hours / week)", 0.0, 40.0, step=1.0, key="in_act")
            st.slider("Sedentary time (hours / day)", 0.0, 16.0, step=0.5, key="in_sed")
            st.slider("Alcohol (units / week)", 0.0, 40.0, step=1.0, key="in_alc")


def current_patient() -> tuple[dict, dict]:
    s = st.session_state
    smoker = bool(s["in_smoker"])
    pack_years = (s["in_cigs"] / 20.0) * s["in_years"] if smoker else 0.0
    patient = {"age": s["in_age"], "male": int(s["in_sex"] == "Male"), "totChol": s["in_chol"], "sysBP": s["in_sbp"],
               "diaBP": s["in_dbp"], "BMI": s["in_bmi"], "heartRate": s["in_hr"], "glucose": s["in_glu"],
               "BPMeds": int(s["in_bpm"]), "prevalentStroke": int(s["in_stroke"]), "prevalentHyp": int(s["in_hyp"]),
               "diabetes": int(s["in_dia"]), "smoking_pack_years": pack_years}
    lifestyle = {"sleep_variability_h": s["in_slp"], "physical_activity_met_h": s["in_act"],
                 "smoking_pack_years": pack_years, "sedentary_h_per_day": s["in_sed"],
                 "alcohol_units_per_week": s["in_alc"]}
    return patient, lifestyle


@st.cache_data(max_entries=256, show_spinner=False)
def predict_cached(items: tuple):
    patient = dict(items)
    pred = rp.predict(patient).iloc[0].to_dict()
    contribs, _ = rp.explain(patient, k=13)
    return pred, contribs[0]


def predict(patient: dict):
    return predict_cached(tuple(sorted(patient.items())))


def subgroup_reliability(patient):
    fair = metrics.get("framingham_full", {}).get("models", {}).get("xgboost", {}).get("fairness", {})
    sex = "male" if patient["male"] else "female"
    band = str(age_band([patient["age"]], tuple(rp.bundle["config"]["age_bands"]))[0])
    rows = []
    for g, val in (("sex", sex), ("age_band", band)):
        for r in fair.get(g, {}).get("table", []):
            if r["group"] == val:
                rows.append({"subgroup": f"{'Sex' if g == 'sex' else 'Age'}: {val}", "patients": r["n"],
                             "sensitivity (TPR)": r["TPR"], "false-positive rate": r["FPR"],
                             "conformal coverage": r["coverage"], "mean range width": r["mean_range_width"]})
    return pd.DataFrame(rows)


# ================================================================== sidebar
with st.sidebar:
    st.markdown("## ❤️ CardioRisk")
    st.caption("Fairness-aware, uncertainty-quantified 10-year cardiovascular risk")
    role = st.radio("View", ["🩺 Clinician", "🙂 Patient", "🔬 Researcher"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Deployed model** · calibrated XGBoost")
    c1, c2 = st.columns(2)
    c1.metric("AUC", f"{summ['holdout']['auc']:.3f}")
    c2.metric("Brier", f"{summ['holdout']['brier']:.3f}")
    c1.metric("Coverage", f"{summ['conformal']['coverage']:.1%}", help=f"Target ≥ {1 - alpha:.0%}")
    c2.metric("ECE", f"{summ['holdout']['ece']:.3f}")
    st.caption(f"Run `{run_id}`")
    st.divider()
    st.caption("⚠️ " + DISCLAIMER)

# ================================================================== CLINICIAN
if role.endswith("Clinician"):
    ui.hero("Clinician view", "Calibrated 10-year coronary heart disease risk with conformal uncertainty, "
            "explanations and subgroup reliability. Results update as you edit.")
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        input_panel(show_lifestyle=False)
    patient, _ = current_patient()
    pred, contribs = predict(patient)
    with right:
        cset = pred["conformal_set"]
        tone, verdict = {"{1}": ("red", "Event predicted"), "{0}": ("green", "No event predicted"),
                         "{0,1}": ("amber", "Uncertain - both outcomes possible")}.get(cset, ("grey", cset))
        k1, k2, k3 = st.columns(3)
        with k1:
            ui.card("Calibrated 10-year risk", f"{pred['risk']:.1%}",
                    "above screening threshold" if pred["above_threshold"] else "below screening threshold",
                    accent=ui.RED if pred["above_threshold"] else ui.GREEN)
        with k2:
            ui.card(f"{1 - alpha:.0%} risk range", f"{pred['risk_low']:.0%} – {pred['risk_high']:.0%}",
                    f"width {pred['risk_high'] - pred['risk_low']:.0%} · Venn-Abers {pred['va_low']:.0%}–{pred['va_high']:.0%}")
        with k3:
            ui.card(f"{1 - alpha:.0%} conformal set", cset, ui.pill(verdict, tone))
        ui.risk_bar(pred["risk"], pred["risk_low"], pred["risk_high"], rp.threshold)

        t1, t2, t3, t4 = st.tabs(["📊 Why this score", "🔀 What-if", "👥 Population", "⚖️ Subgroup reliability"])
        with t1:
            k = st.slider("Features to show", 3, len(contribs), min(8, len(contribs)), key="nfeat")
            st.altair_chart(charts.shap_bars(contribs[:k], height=34 * k + 40), use_container_width=True)
            st.caption("SHAP attributions of the XGBoost model in log-odds. Red bars push the risk up, blue bars "
                       "pull it down. Hover for values.")
        with t2:
            st.markdown("Adjust modifiable measurements to see how the estimate moves.")
            c1, c2 = st.columns(2)
            sbp = c1.slider("Systolic BP", 90, 220, int(patient["sysBP"]), key="wi_sbp")
            chol = c2.slider("Total cholesterol", 120, 400, int(patient["totChol"]), key="wi_chol")
            bmi = c1.slider("BMI", 17.0, 45.0, float(patient["BMI"]), 0.5, key="wi_bmi")
            glu = c2.slider("Glucose", 60, 250, int(patient["glucose"]), key="wi_glu")
            changes = {"Systolic BP": ("sysBP", sbp), "Cholesterol": ("totChol", chol), "BMI": ("BMI", bmi),
                       "Glucose": ("glucose", glu)}
            rows = [{"scenario": "Current", "risk": pred["risk"], "lo": pred["risk_low"], "hi": pred["risk_high"]}]
            combined = dict(patient)
            for label_, (col, val) in changes.items():
                if float(val) != float(patient[col]):
                    one = {**patient, col: float(val)}
                    p1, _ = predict(one)
                    rows.append({"scenario": f"{label_} → {val:g}", "risk": p1["risk"], "lo": p1["risk_low"], "hi": p1["risk_high"]})
                    combined[col] = float(val)
            if len(rows) > 2:
                pc, _ = predict(combined)
                rows.append({"scenario": "All changes combined", "risk": pc["risk"], "lo": pc["risk_low"], "hi": pc["risk_high"]})
            df = pd.DataFrame(rows)
            if len(df) > 1:
                d = df["risk"].iloc[-1] - pred["risk"]
                st.metric("Scenario risk", f"{df['risk'].iloc[-1]:.1%}", f"{d:+.1%}", delta_color="inverse")
            st.altair_chart(charts.whatif(df, height=46 * len(df) + 50), use_container_width=True)
            st.caption("Associational model: shows how the *prediction* responds, not the causal effect of treatment.")
        with t3:
            hold = holdout_scores("framingham_full", run_id).rename(columns={"xgboost": "risk"})
            pct = (hold["risk"] < pred["risk"]).mean()
            st.markdown(f"This patient's risk is higher than **{pct:.0%}** of patients in the untouched Framingham "
                        f"holdout ({len(hold)} patients); **{(hold['risk'] >= rp.threshold).mean():.0%}** of them are "
                        "above the screening threshold.")
            st.altair_chart(charts.population(hold, pred["risk"], rp.threshold), use_container_width=True)
        with t4:
            sg = subgroup_reliability(patient)
            st.dataframe(sg, hide_index=True, use_container_width=True, column_config={
                c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                for c in ["sensitivity (TPR)", "false-positive rate", "conformal coverage"]})
            st.caption("Measured on the untouched holdout. Lower coverage or wider ranges mean the model is less "
                       "certain for patients in this demographic group.")
        if cset == "{0,1}":
            st.warning("**Uncertain outcome.** At 90% confidence the model cannot exclude either outcome for this "
                       "patient - rely on clinical judgement.")

# ================================================================== PATIENT
elif role.endswith("Patient"):
    ui.hero("Your heart-health estimate", "A plain-language look at your estimated 10-year risk of a heart event. "
            "Please discuss any result with your doctor.")
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        input_panel(show_lifestyle=True)
    patient, lifestyle = current_patient()
    pred, contribs = predict(patient)
    n, lo, hi = round(pred["risk"] * 100), round(pred["risk_low"] * 100), round(pred["risk_high"] * 100)
    with right:
        c1, c2 = st.columns([1.05, 1])
        with c1:
            st.markdown(f"<div class='card'><div class='label'>Out of 100 people like you</div>"
                        f"<div class='big-number'>{n}</div><div class='sub'>are expected to have a heart event "
                        f"within 10 years. The model's likely range for you is <b>{lo}–{hi} in 100</b>.</div></div>",
                        unsafe_allow_html=True)
            st.write("")
            if pred["conformal_set"] == "{0,1}":
                st.info("The model is **not fully certain** about your result, so your doctor's view matters especially.")
            st.markdown("##### What is shaping your estimate")
            for (name, value, s), line in zip(contribs[:5], plain_language(contribs[:5])):
                ui.driver_line(line, s > 0)
        with c2:
            st.altair_chart(charts.waffle(min(n, 100), min(max(hi, n), 100), height=300), use_container_width=False)

        st.markdown("##### 💡 Try some changes")
        cols = st.columns(3)
        scen = {"Blood pressure to 120": {"sysBP": 120.0, "diaBP": 80.0},
                "Cholesterol to 190": {"totChol": 190.0},
                "BMI to 24": {"BMI": 24.0}}
        for col, (label_, ch) in zip(cols, scen.items()):
            new, _ = predict({**patient, **ch})
            col.metric(label_, f"{round(new['risk'] * 100)} in 100", f"{round(new['risk'] * 100) - n:+d}",
                       delta_color="inverse")
        st.caption("These show how the estimate responds - talk to your doctor about what is right for you.")

        st.markdown("##### 🌙 Your Lifestyle Risk Score")
        lrs_all = float(lifestyle_risk_score(pd.DataFrame([lifestyle])).iloc[0])
        comp = pd.DataFrame([{"component": LRS_COMPONENTS[c][3], "your value": f"{lifestyle[c]:.3g}",
                              "score": float(normalise_component(c, [lifestyle[c]])[0])} for c in LRS_COMPONENTS])
        c1, c2 = st.columns([1, 2.2])
        with c1:
            tone = ui.GREEN if lrs_all < 0.3 else (ui.AMBER if lrs_all < 0.55 else ui.RED)
            ui.card("Lifestyle Risk Score", f"{lrs_all:.2f}", "0 = healthiest, 1 = highest risk", accent=tone)
            worst = comp.sort_values("score", ascending=False).iloc[0]
            st.write("")
            st.markdown(f"Biggest opportunity: **{worst['component'].split(' (')[0].lower()}**.")
        with c2:
            st.altair_chart(charts.lifestyle(comp), use_container_width=True)
        st.caption("The risk model uses only the smoking part of this score (Framingham records no sleep, activity, "
                   "sedentary or alcohol data); the other parts are shown for guidance.")
    ui.disclaimer(DISCLAIMER)

# ================================================================== RESEARCHER
else:
    ui.hero("Researcher view", "Reliability evidence across generalisation, calibration, conformal uncertainty, "
            "explainability and fairness. Charts are interactive: hover for values, click legends to highlight.")
    if not metrics:
        st.info("No metrics found for this run.")
        st.stop()
    audit = metrics.get("data_audit", {})
    exps = [e for e in EXPERIMENTS if e in metrics]
    labels = {"framingham_full": "E1 · Framingham + LRS", "transfer_harmonised": "E2 · Cross-dataset transfer",
              "cleveland_8feature": "E3 · Cleveland 8-feature"}
    tabs = st.tabs(["🗂️ Data audit"] + [labels[e] for e in exps])
    with tabs[0]:
        ds = pd.DataFrame(audit.get("datasets", {})).T.reset_index().rename(columns={"index": "dataset"})
        ds["dataset"] = ds["dataset"].map(lambda d: D.DATASET_TITLES.get(d, d))
        st.dataframe(ds, hide_index=True, use_container_width=True, column_config={
            "prevalence": st.column_config.ProgressColumn("prevalence", min_value=0, max_value=1, format="%.2f"),
            "source": st.column_config.TextColumn("source", width="large")})
        for k, v in audit.get("overlaps", {}).items():
            a, b = k.split(" in ")
            st.error(f"**Integrity finding:** {v:.0%} of {D.DATASET_TITLES.get(a, a)} records are verbatim copies of "
                     f"{D.DATASET_TITLES.get(b, b)} records - it is a subset, not an independent cohort.")

    for tab, e in zip(tabs[1:], exps):
        r = metrics[e]
        with tab:
            st.markdown(f"**{EXPERIMENTS[e].title}.** {EXPERIMENTS[e].description}")
            hx = r["models"]["xgboost"]
            k = st.columns(5)
            k[0].metric("Holdout AUC", f"{hx['holdout']['calibrated']['auc']:.3f}",
                        help=f"95% CI {hx['holdout']['calibrated']['auc_ci95']}")
            k[1].metric("Brier", f"{hx['holdout']['calibrated']['brier']:.4f}",
                        f"{hx['holdout']['calibrated']['brier'] - hx['holdout']['raw']['brier']:+.4f} vs raw", delta_color="inverse")
            k[2].metric("ECE", f"{hx['holdout']['calibrated']['ece']:.3f}",
                        f"{hx['holdout']['calibrated']['ece'] - hx['holdout']['raw']['ece']:+.3f} vs raw", delta_color="inverse")
            k[3].metric("Conformal coverage", f"{hx['conformal']['coverage']:.1%}", help=f"target ≥ {1 - alpha:.0%}")
            k[4].metric("Calibration", hx["calibration"]["chosen"].title())

            sub = st.tabs(["Discrimination & calibration", "Uncertainty", "Fairness", "Explainability", "Transfer",
                           "Static figures"])
            with sub[0]:
                hold = holdout_scores(e, run_id)
                curves = {MODEL_NAMES[m]: (hold["y"].values, hold[m].values) for m in r["models"]}
                c1, c2 = st.columns(2)
                c1.markdown("**Reliability (holdout, calibrated)**")
                c1.altair_chart(charts.reliability(curves), use_container_width=True)
                c2.markdown("**ROC (holdout)**")
                c2.altair_chart(charts.roc(curves), use_container_width=True)
                rows = []
                for m, mm in r["models"].items():
                    for v in ("raw", "calibrated"):
                        x = mm["holdout"][v]
                        rows.append({"model": f"{MODEL_NAMES[m]} · {v}", "family": MODEL_NAMES[m], "AUC": x["auc"],
                                     "lo": x["auc_ci95"][0], "hi": x["auc_ci95"][1]})
                st.markdown("**AUC with 95% bootstrap CI**")
                st.altair_chart(charts.ci_dots(pd.DataFrame(rows), "AUC", "lo", "hi", "model", "family", "AUC"),
                                use_container_width=True)
                tbl = pd.DataFrame([{"model": MODEL_NAMES[m], "probabilities": v, **{kk: mm["holdout"][v][kk] for kk in
                                     ("brier", "ece", "o_e_ratio", "calibration_slope", "log_loss")}}
                                    for m, mm in r["models"].items() for v in ("raw", "platt", "isotonic", "calibrated")])
                st.dataframe(tbl, hide_index=True, use_container_width=True)
            with sub[1]:
                c1, c2 = st.columns([1.2, 1])
                with c1:
                    st.markdown("**Conformal validity: empirical vs nominal coverage**")
                    st.altair_chart(charts.coverage(r["coverage_curve"]), use_container_width=True)
                with c2:
                    rows = []
                    for m, mm in r["models"].items():
                        cm = mm["conformal"]
                        rows += [{"model": MODEL_NAMES[m], "set": s_, "fraction": cm[f]} for s_, f in
                                 (("singleton", "frac_singleton"), ("ambiguous {0,1}", "frac_ambiguous"), ("empty", "frac_empty"))]
                    st.markdown(f"**Prediction-set composition (α = {alpha})**")
                    st.altair_chart(charts.grouped_bars(pd.DataFrame(rows), "set", "fraction", "model", "fraction of patients",
                                                        domain=[0, 1]), use_container_width=True)
                st.dataframe(pd.DataFrame({MODEL_NAMES[m]: {**mm["conformal"], **{f"range {a}": b for a, b in mm["risk_range"].items()},
                                                            **{f"Venn-Abers {a}": b for a, b in mm["venn_abers"].items()}}
                                           for m, mm in r["models"].items()}), use_container_width=True)
            with sub[2]:
                model = st.segmented_control("Model", list(r["models"]), format_func=MODEL_NAMES.get,
                                             default="xgboost", key=f"fm_{e}") or "xgboost"
                for g, fg in r["models"][model]["fairness"].items():
                    t = pd.DataFrame(fg["table"])
                    t = t.iloc[sorted(range(len(t)), key=lambda i: group_order(t["group"].iloc[i]))]
                    st.markdown(f"##### By {'sex' if g == 'sex' else 'age band'}")
                    c1, c2 = st.columns(2)
                    long = t.melt(id_vars="group", value_vars=["TPR", "FPR", "coverage"], var_name="metric")
                    c1.markdown("*Unequal accuracy* - error rates and coverage")
                    c1.altair_chart(charts.grouped_bars(long, "group", "value", "metric", "rate", domain=[0, 1],
                                                        ref=1 - alpha), use_container_width=True)
                    long = t.melt(id_vars="group", value_vars=["mean_range_width", "ambiguous_rate"], var_name="metric")
                    c2.markdown("*Unequal confidence* - risk-range width and ambiguous-set rate")
                    c2.altair_chart(charts.grouped_bars(long, "group", "value", "metric", "value"), use_container_width=True)
                    gp = fg["gaps"]
                    m = st.columns(4)
                    for col, key, name in zip(m, ["equal_opportunity_gap", "equalized_odds_gap", "coverage_gap", "range_width_ratio"],
                                              ["Equal Opportunity gap", "Equalized Odds gap", "Coverage gap", "Range-width ratio"]):
                        col.metric(name, f"{gp[key]['value']:.3f}", help=f"95% bootstrap CI {gp[key]['ci95']}")
                    tst = gp["range_width_difference_test"]
                    st.caption(f"Range-width difference: {tst['test']}, p = {tst['p_value']:.2g}")
                    st.divider()
            with sub[3]:
                stab = r["shap"]["stability"]
                c1, c2 = st.columns([1.3, 1])
                with c1:
                    st.markdown(f"**SHAP rank stability over bootstraps** - verdict: **{stab['verdict']}**")
                    st.altair_chart(charts.stability(pd.DataFrame(r["shap"]["stability_table"])), use_container_width=True)
                with c2:
                    st.metric("Mean top-5 rank variance", stab["mean_top_k_rank_variance"])
                    st.metric("Resamples with identical top-5", f"{stab['frac_resamples_same_top_k_set']:.0%}")
                    st.markdown("**Representative patients**")
                    for tag, p in r["representative_patients"].items():
                        st.markdown(f"- *{tag.replace('_', ' ')}*: {p['risk']:.1%} "
                                    f"({p['range_low']:.0%}–{p['range_high']:.0%}), outcome {p['outcome']}")
                if "cross_dataset" in r["shap"]:
                    cd = pd.DataFrame(r["shap"]["cross_dataset"])
                    cohort_cols = [c for c in cd.columns if c != "feature" and not c.startswith(("rank_", "shift_"))]
                    st.markdown("**Cross-dataset SHAP attribution profiles** (click legend to highlight)")
                    st.altair_chart(charts.shap_profiles(cd[["feature"] + cohort_cols]), use_container_width=True)
                    gd = r["shap"]["generalisation_driver"]
                    st.info(f"Named driver of generalisation failure: **{gd['feature']}** "
                            f"(mean |attribution shift| {gd['mean_abs_attribution_shift']:.3f})")
            with sub[4]:
                ext = r.get("external", {})
                if not ext:
                    st.info("This experiment has no external cohorts.")
                else:
                    rows, notes = [], []
                    hc = hx["holdout"]["calibrated"]
                    rows.append({"cohort": "Development holdout", "AUC": hc["auc"], "lo": hc["auc_ci95"][0],
                                 "hi": hc["auc_ci95"][1], "O/E": hc["o_e_ratio"], "coverage": hx["conformal"]["coverage"],
                                 "ECE": hc["ece"], "kind": "development"})
                    for k_, v in ext.items():
                        if v["status"] != "evaluated":
                            notes.append(f"**{D.DATASET_TITLES[k_]}** - {v['status']}: {v['reason']}")
                            continue
                        x = v["models"]["xgboost"]
                        rows.append({"cohort": D.DATASET_TITLES[k_], "AUC": x["calibrated"]["auc"],
                                     "lo": x["calibrated"]["auc_ci95"][0], "hi": x["calibrated"]["auc_ci95"][1],
                                     "O/E": x["calibrated"]["o_e_ratio"], "coverage": x["conformal"]["coverage"],
                                     "ECE": x["calibrated"]["ece"],
                                     "kind": "external (imputed)" if v.get("missing_fraction") else "external"})
                    df = pd.DataFrame(rows)
                    c1, c2 = st.columns(2)
                    c1.markdown("**Discrimination (AUC, 95% CI)**")
                    c1.altair_chart(charts.ci_dots(df, "AUC", "lo", "hi", "cohort", "kind", "AUC", ref=0.5),
                                    use_container_width=True)
                    long = df.melt(id_vars="cohort", value_vars=["coverage"], var_name="metric")
                    c2.markdown(f"**Conformal coverage** (dashed = {1 - alpha:.0%} guarantee)")
                    c2.altair_chart(charts.grouped_bars(long, "cohort", "value", "metric", "coverage", domain=[0, 1],
                                                        ref=1 - alpha, height=260), use_container_width=True)
                    c1, c2 = st.columns(2)
                    oe = df.assign(lo=df["O/E"], hi=df["O/E"])
                    c1.markdown("**Observed / expected events** (1 = perfectly calibrated)")
                    c1.altair_chart(charts.ci_dots(oe, "O/E", "lo", "hi", "cohort", "kind", "O/E ratio", ref=1.0, fmt=".2f"),
                                    use_container_width=True)
                    statuses = tuple((k_, v["status"]) for k_, v in ext.items())
                    ex = external_scores(e, run_id, statuses)
                    hold = holdout_scores(e, run_id)
                    curves = {"Development holdout": (hold["y"].values, hold["xgboost"].values)}
                    curves.update({D.DATASET_TITLES[k_]: v for k_, v in ex.items()})
                    c2.markdown("**Reliability across cohorts (frozen model)**")
                    c2.altair_chart(charts.reliability(curves, height=300), use_container_width=True)
                    for n_ in notes:
                        st.caption(n_)
                    imp = {D.DATASET_TITLES[k_]: v["missing_fraction"] for k_, v in ext.items()
                           if v["status"] == "evaluated" and v.get("missing_fraction")}
                    if imp:
                        st.caption("Imputed with frozen training medians (fraction missing): " +
                                   "; ".join(f"{k_}: " + ", ".join(f"{c} {f:.0%}" for c, f in v.items()) for k_, v in imp.items()))
            with sub[5]:
                figs = sorted((RUNS_DIR / run_id / "figures").glob(f"{e}__*.png"))
                for i in range(0, len(figs), 2):
                    cs = st.columns(2)
                    for c, f in zip(cs, figs[i:i + 2]):
                        c.image(str(f), caption=f.stem.split("__")[1].replace("_", " "), use_container_width=True)
