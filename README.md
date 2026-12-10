# Fairness-Aware, Uncertainty-Quantified CVD Risk Prediction

A working, end-to-end implementation of the framework proposed in
*"Fairness-Aware and Uncertainty-Quantified Cardiovascular Risk Prediction Using Machine Learning:
A Review of Generalisation, Explainability, and Reliability Challenges"* (ICUIS-2026).

Every module in the paper is implemented, run on the real public datasets, and evaluated:
cross-dataset generalisation with a frozen model, a mandatory calibration layer, conformal uncertainty,
SHAP explainability with stability analysis, and fairness measured on **both accuracy and confidence**.

> Research prototype for decision support. Not a medical device and not clinically validated.

---

## Quick start

**New to the project? Follow the step-by-step guide in [HOW_TO_RUN.md](HOW_TO_RUN.md).** It covers setup, data,
training, the web app, command-line prediction, the report PDF and troubleshooting.

```powershell
pip install -r requirements.txt
python -m cvd_framework.pipeline            # trains, evaluates and writes reports/REPORT.md (~5 min)
streamlit run app/streamlit_app.py          # clinician / patient / researcher front end
python -m pytest -q tests                   # unit tests
```

Other options:

```powershell
python -m cvd_framework.pipeline --quick                       # smoke run (~2 min)
python -m cvd_framework.pipeline --seed 7                      # different seed (logged)
python -m cvd_framework.pipeline --experiments framingham_full
python -m cvd_framework.pipeline --conformal-mode shared       # paper-literal calibration-set reuse
python -m cvd_framework.predict --json "{\"age\":61,\"male\":1,\"totChol\":260,\"sysBP\":165,\"diaBP\":95,\"BMI\":29,\"heartRate\":80,\"glucose\":110,\"BPMeds\":0,\"prevalentStroke\":0,\"prevalentHyp\":1,\"diabetes\":0,\"smoking_pack_years\":30}"
```

## The app

`python -m streamlit run app/streamlit_app.py` opens **CardioRisk**, which has three role views. Every input updates
the results live.

* **Clinician**: example-patient presets and KPI cards (calibrated risk, 90% risk range, conformal set). It has a
  gradient risk bar showing the range band and decision threshold, plus four tabs:
  * interactive SHAP drivers;
  * a **what-if simulator** for blood pressure, cholesterol, BMI and glucose;
  * the patient's position in the untouched holdout population;
  * reliability for the patient's own subgroups.
* **Patient**: a "N in 100 people like you" summary with a 100-person icon grid that shows the uncertainty band,
  plain-language drivers, one-click "try some changes" scenarios, and the full five-part Lifestyle Risk Score.
* **Researcher**: per-experiment interactive charts, recomputed from the saved models:
  * reliability and ROC curves, AUC with confidence intervals, calibration tables;
  * conformal validity curve and prediction-set composition;
  * fairness (unequal accuracy vs unequal confidence), SHAP stability and cross-cohort attribution profiles;
  * frozen-transfer AUC, observed/expected events, coverage and reliability across cohorts;
  * the static figure gallery.

  Click a legend entry to highlight a series.

## Output-snapshot report (PDF)

`docs/CVD_Project_Output_Snapshots.pdf` is a 31-page A4 document with 37 numbered figures and 5 tables. It covers
the architecture, the project structure, pipeline logs, unit tests, CLI inference, every app screen, the pipeline's
result figures and the key results. To regenerate it, start the app, then run:

```powershell
python docs/capture_screens.py      # 18 high-resolution app screenshots -> docs/screenshots/
python docs/build_report_pdf.py     # terminal snapshots + figures + tables -> the PDF
```

Both scripts need `pip install playwright` and drive the installed Google Chrome headlessly.

## Architecture (paper Fig. 1 -> code)

```
 L1  Input datasets ............ cvd_framework/data.py         Framingham (train) | Cleveland, Statlog (+ optional Hungarian, Switzerland, VA) external
 L2  Preprocessing + LRS ....... preprocessing.py, lrs.py      missing policy, 60/20/20 stratified split, train-only scaler/imputer, Lifestyle Risk Score
 L3  ML models ................. models.py                     XGBoost (primary) + Logistic Regression (baseline), GridSearchCV, 5-fold stratified CV
 L4  Calibration layer ......... calibration.py                Platt vs isotonic, chosen by out-of-fold Brier on the calibration partition; ECE, O/E, slope
 L5  Conformal layer ........... conformal.py                  MAPIE split-conformal sets (alpha=0.10) + Venn-Abers patient-level risk ranges
 L6  SHAP layer ................ explain.py                    global profiles, cross-dataset attribution shift, waterfalls, 10-bootstrap rank stability
 L7  Output + fairness ......... fairness.py, predict.py, app/ Equal Opportunity, Equalized Odds, coverage / interval width by sex and age band; 3 role views
     Orchestration / tracking .. pipeline.py, tracking.py, report.py
```

Data flow per experiment:

```
raw -> missing policy -> stratified split ─┬─ train 60% ── GridSearchCV(prep + model) ── fitted pipeline
                                           ├─ calibration 20% ─┬─ calib-fit half: Platt / isotonic + Venn-Abers
                                           │                   └─ conformal half: MAPIE conformalisation
                                           └─ holdout 20% (touched once): metrics, coverage, fairness, SHAP
frozen pipeline + calibrator + conformal set ──> external cohorts (no refit of anything)
```

### Experiments

| id | model | purpose |
|---|---|---|
| **E1 `framingham_full`** | 12 Framingham clinical features + LRS | primary model: full reliability pipeline, deployed in the app |
| **E2 `transfer_harmonised`** | 5 features present in every cohort (age, sex, systolic BP, cholesterol, fasting blood sugar > 120) | frozen Framingham -> Cleveland / Statlog transfer, SHAP attribution shift, calibration under shift |
| **E3 `cleveland_8feature`** | the 8 Cleveland features of Section III-C | in-domain reference; frozen transfer to independent UCI cohorts if present |

## Headline results (seed 42; full tables in `reports/REPORT.md`)

| | E1 Framingham + LRS (XGBoost) | E1 (Logistic Regression) |
|---|---|---|
| Holdout AUC (raw -> calibrated) | 0.721 | 0.735 |
| Brier raw -> calibrated (Platt) | 0.1148 -> 0.1143 | 0.1115 -> 0.1113 |
| ECE raw -> calibrated | 0.031 -> 0.029 | 0.025 -> 0.021 |
| Conformal coverage (target ≥ 0.90) | **0.911** | **0.908** |
| Mean 90% risk-range width | 0.13 | 0.10 |
| SHAP top-5 rank variance (10 bootstraps) | 0.0 (stable): age, systolic BP, LRS, sex, cholesterol | |

Fairness (E1 XGBoost holdout). The two failure modes the paper separates both show up:
* **Unequal confidence.** Risk ranges widen sharply with age: mean width is 0.09 for < 50, 0.16 for 50–59 and 0.22
  for ≥ 60 (Kruskal-Wallis p ≈ 1e-79). Ranges are also wider for men than for women (0.146 vs 0.122,
  Mann-Whitney p ≈ 1e-10). Conformal coverage stays between 0.88 and 0.92 in every subgroup.
* **Unequal accuracy.** At a single threshold, under-50s have much lower sensitivity (TPR ≈ 0.28 vs 1.0 for ≥ 60).
  The Equal Opportunity gap is large, because 10-year risk is dominated by age.

### Frozen cross-dataset transfer (no retraining, no recalibration)

**E2: Framingham -> four UCI hospitals** (5 harmonised features; development holdout AUC 0.710, coverage 0.932)

| Cohort | n | AUC [95% CI] | ECE | O/E | Conformal coverage | Missing data |
|---|---|---|---|---|---|---|
| Cleveland | 303 | 0.668 [0.608, 0.733] | 0.219 | 1.86 | 0.835 | complete |
| Hungarian | 262 | 0.678 [0.609, 0.740] | 0.195 | 2.07 | 0.813 | complete |
| VA Long Beach | 100 | 0.609 [0.451, 0.751] | 0.373 | 1.92 | 0.900 | complete |
| Switzerland | 123 | 0.561 [0.305, 0.794] | 0.699 | 3.97 | 0.553 | cholesterol never recorded -> imputed |
| *Statlog (subset of Cleveland)* | 270 | 0.661 | 0.213 | 1.81 | 0.844 | complete |

The failure is **systematic, not a dataset artefact**: three independent hospitals reproduce it. Discrimination
falls modestly. Calibration fails silently: every cohort has O/E between 1.9 and 4, so the model under-predicts
disease by a factor of about two or more, partly because current angiographic disease differs from 10-year incident
CHD. Conformal coverage drops below the 90% guarantee wherever exchangeability is broken. SHAP names *fasting blood
sugar > 120* as the feature whose attribution shifts most.

**E3: Cleveland 8-feature model -> independent UCI hospitals** (holdout AUC 0.928)

| Cohort | n | AUC [95% CI] | ECE | O/E | Conformal coverage | Missing data (imputed with frozen training medians) |
|---|---|---|---|---|---|---|
| Hungarian | 294 | 0.813 [0.765, 0.860] | 0.242 | 0.82 | 0.963 | ca 99%, slope 65% |
| VA Long Beach | 200 | 0.663 [0.580, 0.743] | 0.147 | 1.25 | 0.930 | ca 99%, slope 51%, thalach/oldpeak/exang 27% |
| Switzerland | 123 | 0.660 [0.494, 0.823] | 0.349 | 1.60 | 0.984 | ca 96%, slope 14% |

Because the major-vessels count (`ca`) is almost never recorded outside Cleveland, these figures measure the model
*as deployed on incomplete data*. SHAP correctly flags `ca` as the largest attribution shift, but that shift is
mostly caused by the imputation, not by a change in the disease mechanism. Statlog is excluded from E3 as leaked
data.

## Design decisions where the paper could not be implemented literally

These came out of checking the paper against the real data. Each one is documented in code and in the report.

1. **Statlog is not an independent cohort.** All 270 Statlog records are verbatim copies of Cleveland records.
   The automatic data audit flags this. E3 refuses to use Statlog as an external set, because that would be data
   leakage. E2 still reports it, as the paper asks, but it adds no independent evidence. Truly independent cohorts
   with the same 13 attributes (Hungarian, Switzerland, VA Long Beach) are used automatically if you place them in
   `data/raw/`.
2. **Framingham and Cleveland share only 5 features.** The 8 Cleveland features (chest pain type, thalach, exang,
   oldpeak, slope, ca) do not exist in Framingham, so a frozen Framingham model cannot be applied to them. The
   transfer model (E2) uses the harmonised intersection, and the 8-feature model is E3. Resting heart rate
   (Framingham) is *not* equivalent to the maximum exercise heart rate in Cleveland (thalach), so it is not mapped.
3. **Label shift.** Framingham predicts *incident 10-year CHD* (~15% prevalence). Cleveland labels *current
   angiographic disease* (~46%). Part of the transfer failure is this outcome mismatch. The O/E ratio makes it visible.
4. **Lifestyle Risk Score.** It is implemented exactly as specified: five components, each min-max normalised to 0-1
   with fixed reference ranges, and LRS = 0.2 × sum. No public cohort here records sleep regularity, activity,
   sedentary time or alcohol. Framingham records cigarettes per day, so smoking pack-years are approximated as
   cigs/20 × (age − 18), and the equal weights are re-normalised over the available components. The app accepts all
   five inputs for the patient view, but only the smoking component reaches the risk model.
5. **Calibration-set reuse.** Fitting the calibrator and conformalising on the same rows breaks exchangeability.
   By default (`conformal_mode=split`) the 20% calibration partition is halved. `--conformal-mode shared`
   reproduces the paper's literal wording.
6. **"Probability intervals" vs conformal sets.** Conformal classification guarantees coverage of the *label*. Its
   output is a set: {0}, {1} or {0,1}. That is what MAPIE produces, with ≥ 90% coverage verified on the holdout.
   For the paper's "72% -> 65–81%" style range, each patient gets a **90% risk range**: the 5th–95th percentile of
   their calibrated risk across 30 bootstrap-refitted models, each with its own calibrator (model uncertainty).
   It is centred on the reported risk (100% containment on the holdout) and widens for under-represented
   profiles. Its width is what the fairness layer compares across subgroups. An Inductive Venn-Abers interval,
   which carries a formal calibration-validity guarantee, is also reported. It was not used as the headline range
   because it is isotonic-based and very narrow, and when Platt scaling is selected it often does not contain the
   reported point.
7. **Missing data.** Listwise deletion is used, except glucose (9% missing), which is median-imputed with
   statistics from the training partition only. This is the paper's "imputation where deletion would
   disproportionately reduce the dataset" rule, with a 5% threshold.
8. **Incomplete external cohorts.** External sets use listwise deletion, as on the development data. If that leaves
   fewer than 30 patients, every patient is scored the way a deployed frozen model would score them: missing inputs
   are filled with the *training-partition* medians already stored in the pipeline, and nothing is refitted. The
   report labels each such cohort and lists its missingness rates.
9. **XGBoost explanations** are on the base model's log-odds. The calibration map is monotone, so it keeps the
   feature ranking.

## Outputs

* `reports/REPORT.md`: full results with tables and figures (regenerated each run)
* `runs/<run_id>/`: `params.json` (seed, config, library versions), `metrics.json`, CSV tables, `figures/`;
  `runs/index.csv` lists all runs
* `models/<experiment>.joblib`: deployable bundles (pipeline, calibrator, MAPIE conformaliser, Venn-Abers, threshold)

## Data

Put these in `data/raw/`:

| file | source |
|---|---|
| `framingham.csv` | Framingham teaching dataset (Kaggle "heart-disease-prediction-using-logistic-regression"), 4,240 × 16 |
| `processed.cleveland.data` | https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/ |
| `heart.dat` | https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/heart/ |
| optional `processed.hungarian.data`, `processed.switzerland.data`, `processed.va.data` | same UCI folder as Cleveland |
