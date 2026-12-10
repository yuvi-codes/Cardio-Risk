"""Unit tests for the framework's building blocks (synthetic data, fast)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cvd_framework.calibration import (expected_calibration_error, fixed_calibration,  # noqa: E402
                                       select_calibration)
from cvd_framework.config import Config, ExperimentSpec  # noqa: E402
from cvd_framework.conformal import (BootstrapRiskRange, VennAbers, conformal_metrics, fit_conformal,  # noqa: E402
                                     prediction_sets)
from cvd_framework.fairness import age_band, fairness_gaps, group_table  # noqa: E402
from cvd_framework.lrs import LifestyleRiskScore, lifestyle_risk_score, pack_years  # noqa: E402
from cvd_framework.models import tune  # noqa: E402
from cvd_framework.preprocessing import apply_missing_policy, split_calibration, three_way_split  # noqa: E402


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.uniform(30, 75, n), "sysBP": rng.normal(130, 20, n), "totChol": rng.normal(230, 40, n),
        "sex": rng.integers(0, 2, n), "high_fbs": rng.integers(0, 2, n),
    })
    logit = -9 + 0.08 * df.age + 0.02 * df.sysBP + 0.5 * df.sex + 0.4 * df.high_fbs
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


SPEC = ExperimentSpec(name="t", title="t", dataset="x", continuous=["age", "sysBP", "totChol"],
                      binary=["sex", "high_fbs"])


# ---------------------------------------------------------------- LRS
def test_lrs_equal_weights_all_components():
    row = pd.DataFrame([{"sleep_variability_h": 2.5, "physical_activity_met_h": 0.0, "smoking_pack_years": 60,
                         "sedentary_h_per_day": 16, "alcohol_units_per_week": 40}])
    assert lifestyle_risk_score(row).iloc[0] == pytest.approx(1.0)
    row2 = pd.DataFrame([{"sleep_variability_h": 0, "physical_activity_met_h": 30, "smoking_pack_years": 0,
                          "sedentary_h_per_day": 0, "alcohol_units_per_week": 0}])
    assert lifestyle_risk_score(row2).iloc[0] == pytest.approx(0.0)
    # one component at max, rest best -> 0.2
    row3 = row2.assign(smoking_pack_years=60)
    assert lifestyle_risk_score(row3).iloc[0] == pytest.approx(0.2)


def test_lrs_subset_renormalises_and_transformer_drops_raw():
    df = pd.DataFrame({"smoking_pack_years": [0, 30, 60, 120]})
    t = LifestyleRiskScore(components=("smoking_pack_years",)).fit_transform(df)
    assert list(t.columns) == ["LRS"]
    assert np.allclose(t["LRS"], [0, 0.5, 1, 1])


def test_pack_years_proxy():
    assert pack_years([20], [48], [1])[0] == pytest.approx(30.0)
    assert pack_years([20], [48], [0])[0] == 0.0


# ---------------------------------------------------------------- splitting
def test_three_way_split_is_disjoint_stratified_and_sized():
    df = synthetic().reset_index().rename(columns={"index": "rid"})
    cfg = Config()
    tr, ca, ho = three_way_split(df, cfg)
    ids = [set(x["rid"]) for x in (tr, ca, ho)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert len(tr) + len(ca) + len(ho) == len(df)
    assert abs(len(tr) / len(df) - 0.6) < 0.01 and abs(len(ho) / len(df) - 0.2) < 0.01
    for part in (tr, ca, ho):
        assert abs(part.target.mean() - df.target.mean()) < 0.01
    a, b = split_calibration(ca, cfg)
    assert not set(a.rid) & set(b.rid)


def test_missing_policy_deletes_low_and_keeps_high_missingness():
    df = synthetic(1000)
    df.loc[:9, "sysBP"] = np.nan          # 1% -> listwise
    df.loc[:199, "totChol"] = np.nan      # 20% -> impute
    out, info = apply_missing_policy(df, ["age", "sysBP", "totChol", "sex", "high_fbs"], 0.05)
    assert info["imputed_columns"] == ["totChol"]
    assert out["sysBP"].notna().all() and len(out) == 990


# ---------------------------------------------------------------- end-to-end small
@pytest.fixture(scope="module")
def fitted():
    df = synthetic()
    cfg = Config(quick=True)
    tr, ca, ho = three_way_split(df, cfg)
    cf, co = split_calibration(ca, cfg)
    cols = SPEC.raw_inputs
    pipe, _ = tune("logistic_regression", SPEC, tr[cols], tr.target, cfg)
    return cfg, pipe, cf, co, ho, cols


def test_calibration_selection_and_ece(fitted):
    cfg, pipe, cf, co, ho, cols = fitted
    model, info = select_calibration(pipe, cf[cols], cf.target, cfg.seed)
    assert info["chosen"] in ("platt", "isotonic")
    p = model.predict_proba(ho[cols])[:, 1]
    assert ((0 <= p) & (p <= 1)).all()
    assert expected_calibration_error(ho.target, p) < 0.1


def test_conformal_coverage_guarantee(fitted):
    cfg, pipe, cf, co, ho, cols = fitted
    model = fixed_calibration(pipe, "platt", cf[cols], cf.target)
    mapie = fit_conformal(model, co[cols], co.target, alpha=0.1)
    m = conformal_metrics(prediction_sets(mapie, ho[cols]), ho.target)
    assert m["coverage"] >= 0.86     # 0.90 nominal, finite-sample slack


def test_venn_abers_interval_contains_isotonic_point(fitted):
    cfg, pipe, cf, co, ho, cols = fitted
    iso = fixed_calibration(pipe, "isotonic", cf[cols], cf.target)
    va = VennAbers().fit(iso.raw_proba(cf[cols]), cf.target)
    lo, hi, merged = va.predict_interval(iso.raw_proba(ho[cols].head(200)))
    p = iso.predict_proba(ho[cols].head(200))[:, 1]
    assert (lo <= hi).all() and ((merged >= lo) & (merged <= hi)).all()
    assert ((p >= lo - 1e-9) & (p <= hi + 1e-9)).all()


# ---------------------------------------------------------------- fairness
def test_fairness_metrics():
    frame = pd.DataFrame({"y": [1, 1, 0, 0, 1, 1, 0, 0], "yhat": [1, 1, 0, 0, 1, 0, 1, 0],
                          "p": [.9, .8, .1, .2, .7, .3, .6, .2], "covered": [1] * 8, "set_size": [1] * 8,
                          "rng_width": [.01, .01, .01, .01, .03, .03, .03, .03],
                          "va_width": [.01] * 8,
                          "sex": ["f"] * 4 + ["m"] * 4})
    t = group_table(frame, "sex").set_index("group")
    assert t.loc["f", "TPR"] == 1.0 and t.loc["m", "TPR"] == 0.5
    assert t.loc["f", "FPR"] == 0.0 and t.loc["m", "FPR"] == 0.5
    g = fairness_gaps(frame, "sex", n_boot=20)
    assert g["equal_opportunity_gap"]["value"] == 0.5
    assert g["equalized_odds_gap"]["value"] == 0.5
    assert list(age_band([45, 55, 65])) == ["<50", "50-59", ">=60"]


def test_bootstrap_risk_range_is_centred(fitted):
    cfg, pipe, cf, co, ho, cols = fitted
    model = fixed_calibration(pipe, "platt", cf[cols], cf.target)
    tr = synthetic(seed=5)
    rr = BootstrapRiskRange(n_members=15, level=0.9, seed=1).fit(pipe, "platt", tr[cols], tr.target,
                                                                 cf[cols], cf.target)
    lo, hi = rr.predict_interval(ho[cols].head(300))
    p = model.predict_proba(ho[cols].head(300))[:, 1]
    assert (lo <= hi).all() and (hi - lo).mean() > 0
    assert np.mean((p >= lo) & (p <= hi)) > 0.6
