"""Layer 7 - risk output: patient-level inference API used by the app and CLI.

    python -m cvd_framework.predict --json "{\"age\": 61, \"male\": 1, ...}"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .conformal import prediction_sets, set_labels
from .explain import PipelineExplainer, plain_language, top_contributions


class RiskPredictor:
    def __init__(self, bundle: dict, model: str = "xgboost"):
        self.bundle = bundle
        self.model_name = model
        m = bundle["models"][model]
        self.pipe, self.calibrated, self.mapie = m["pipe"], m["calibrated"], m["mapie"]
        self.va, self.rr, self.threshold = m["venn_abers"], m["risk_range"], m["threshold"]
        self.inputs = bundle["raw_inputs"]
        self._explainer = PipelineExplainer(self.pipe) if model == "xgboost" else None

    @classmethod
    def load(cls, experiment: str = "framingham_full", model: str = "xgboost", models_dir: Path = MODELS_DIR):
        path = Path(models_dir) / f"{experiment}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `python -m cvd_framework.pipeline` first")
        return cls(joblib.load(path), model)

    def _frame(self, X) -> pd.DataFrame:
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        missing = [c for c in self.inputs if c not in X.columns]
        if missing:
            raise ValueError(f"missing inputs: {missing}")
        return X[self.inputs].astype(float)

    def predict(self, X) -> pd.DataFrame:
        X = self._frame(X)
        p = self.calibrated.predict_proba(X)[:, 1]
        lo, hi = self.rr.predict_interval(X)
        va_lo, va_hi, _ = self.va.predict_interval(self.calibrated.raw_proba(X))
        sets = prediction_sets(self.mapie, X)
        labels = set_labels(sets)
        status = np.where(labels == "{1}", "high risk (confident)",
                          np.where(labels == "{0}", "low risk (confident)", "uncertain - clinical review"))
        conf = 1 - self.bundle["config"]["alpha"]
        return pd.DataFrame({
            "risk": p, "risk_low": lo, "risk_high": hi, "va_low": va_lo, "va_high": va_hi,
            "above_threshold": p >= self.threshold, "conformal_set": labels,
            "conformal_status": status, "confidence_level": conf,
        }, index=X.index)

    def explain(self, X, k: int = 6):
        if self._explainer is None:
            raise ValueError("SHAP explanations are available for the XGBoost model")
        ex = self._explainer(self._frame(X))
        return [top_contributions(ex[i], k) for i in range(len(ex))], ex

    def report(self, patient: dict) -> dict:
        out = self.predict(patient).iloc[0].to_dict()
        contribs, _ = self.explain(patient)
        out["drivers"] = [{"feature": n, "value": v, "shap_log_odds": s} for n, v, s in contribs[0]]
        out["explanation"] = plain_language(contribs[0])
        out["threshold"] = self.threshold
        return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Predict 10-year CVD risk for one patient.")
    ap.add_argument("--experiment", default="framingham_full")
    ap.add_argument("--json", required=True, help="patient record as JSON (raw input columns)")
    a = ap.parse_args(argv)
    rp = RiskPredictor.load(a.experiment)
    print(json.dumps(rp.report(json.loads(a.json)), indent=2, default=str))


if __name__ == "__main__":
    main()
