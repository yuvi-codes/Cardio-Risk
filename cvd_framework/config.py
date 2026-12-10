"""Central configuration: global settings and per-experiment specifications."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RUNS_DIR = PROJECT_ROOT / "runs"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class Config:
    seed: int = 42
    # Section III-C: strict three-way stratified split 60 / 20 / 20
    train_frac: float = 0.60
    calib_frac: float = 0.20
    holdout_frac: float = 0.20
    # Columns whose missing fraction exceeds this are imputed (median, fitted on
    # train only); all other missing values are handled by listwise deletion.
    impute_threshold: float = 0.05
    # Section III-D: GridSearchCV with 5-fold stratified CV on the training data
    cv_folds: int = 5
    grid_scoring: str = "roc_auc"
    # Section III-G: conformal significance level
    alpha: float = 0.10
    # "split": the calibration partition is halved -> one half fits Platt/isotonic,
    #          the other half conformalises (keeps the coverage guarantee exact).
    # "shared": the whole calibration partition is used for both (paper's literal
    #          wording; the guarantee then becomes approximate).
    conformal_mode: str = "split"
    n_bootstrap: int = 500          # bootstrap resamples for metric CIs
    n_range_members: int = 30       # bootstrap ensemble size for patient risk ranges
    n_shap_bootstrap: int = 10      # Section III-H: ten bootstrapped resamples
    shap_top_k: int = 5             # rank variance of the top-five features
    age_bands: tuple = (50, 60)     # -> "<50", "50-59", ">=60"
    quick: bool = False             # tiny grids, for smoke tests

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExperimentSpec:
    name: str
    title: str
    dataset: str                     # loader key in data.LOADERS
    continuous: list                 # standardised features (after LRS step)
    binary: list = field(default_factory=list)
    categorical: list = field(default_factory=list)
    lrs_components: list = field(default_factory=list)  # -> engineered "LRS"
    externals: list = field(default_factory=list)       # frozen-transfer datasets
    sex_col: str = "sex"
    description: str = ""

    @property
    def model_features(self) -> list:
        return list(self.continuous) + list(self.binary) + list(self.categorical)

    @property
    def raw_inputs(self) -> list:
        """Columns the pipeline expects as raw input (LRS is computed inside)."""
        cont = [c for c in self.continuous if c != "LRS"]
        return cont + list(self.binary) + list(self.categorical) + list(self.lrs_components)

    def to_dict(self) -> dict:
        return asdict(self)


UCI_EXTRA = ["hungarian", "switzerland", "va"]

EXPERIMENTS = {
    # Primary model: full Framingham clinical feature set + Lifestyle Risk Score.
    "framingham_full": ExperimentSpec(
        name="framingham_full",
        title="E1 - Framingham clinical model with Lifestyle Risk Score (primary)",
        dataset="framingham",
        continuous=["age", "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose", "LRS"],
        binary=["male", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"],
        lrs_components=["smoking_pack_years"],
        externals=[],
        sex_col="male",
        description="10-year CHD risk on Framingham; full reliability pipeline "
                    "(calibration, conformal, SHAP, fairness). Deployed in the app.",
    ),
    # Frozen cross-dataset transfer: only features measured in all cohorts.
    "transfer_harmonised": ExperimentSpec(
        name="transfer_harmonised",
        title="E2 - Frozen cross-dataset transfer (Framingham -> Cleveland / Statlog)",
        dataset="framingham_harmonised",
        continuous=["age", "sysBP", "totChol"],
        binary=["sex", "high_fbs"],
        externals=["cleveland", "statlog"] + UCI_EXTRA,
        sex_col="sex",
        description="Trained on Framingham using the 5 features shared with the UCI "
                    "cohorts, then applied frozen (no retraining / recalibration).",
    ),
    # Section III-C: the eight Cleveland features.
    "cleveland_8feature": ExperimentSpec(
        name="cleveland_8feature",
        title="E3 - Cleveland eight-feature model (Section III-C feature set)",
        dataset="cleveland",
        continuous=["age", "thalach", "oldpeak", "ca"],
        binary=["sex", "exang"],
        categorical=["cp", "slope"],
        externals=["statlog"] + UCI_EXTRA,
        sex_col="sex",
        description="Age, sex, chest pain type, max heart rate, exercise angina, "
                    "ST depression, ST slope, major vessels.",
    ),
}

FEATURE_LABELS = {
    "age": "Age", "male": "Male sex", "sex": "Male sex", "totChol": "Total cholesterol",
    "sysBP": "Systolic blood pressure", "diaBP": "Diastolic blood pressure", "BMI": "Body-mass index",
    "heartRate": "Resting heart rate", "glucose": "Glucose", "LRS": "Lifestyle Risk Score",
    "BPMeds": "On blood-pressure medication", "prevalentStroke": "Previous stroke",
    "prevalentHyp": "Hypertension", "diabetes": "Diabetes", "high_fbs": "Fasting blood sugar > 120 mg/dl",
    "thalach": "Maximum heart rate achieved", "oldpeak": "ST depression (exercise)",
    "ca": "Number of major vessels (fluoroscopy)", "exang": "Exercise-induced angina",
    "cp": "Chest pain type", "slope": "ST segment slope",
}


def label(feature: str) -> str:
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    for base in ("cp", "slope"):
        if feature.startswith(base + "_"):
            return f"{FEATURE_LABELS[base]} = {feature.split('_', 1)[1]}"
    return feature
