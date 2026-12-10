"""Fairness-aware, uncertainty-quantified cardiovascular risk prediction framework.

Implementation of the seven-layer architecture proposed in
"Fairness-Aware and Uncertainty-Quantified Cardiovascular Risk Prediction Using
Machine Learning" (ICUIS-2026):

    L1 Input datasets            -> cvd_framework.data
    L2 Preprocessing + LRS        -> cvd_framework.preprocessing, cvd_framework.lrs
    L3 ML models (XGBoost, LR)    -> cvd_framework.models
    L4 Calibration layer          -> cvd_framework.calibration
    L5 Conformal prediction layer -> cvd_framework.conformal
    L6 SHAP explainability        -> cvd_framework.explain
    L7 Risk output + fairness     -> cvd_framework.fairness, cvd_framework.predict, app/

Run the whole pipeline with ``python -m cvd_framework.pipeline``.
"""

__version__ = "1.0.0"
