# How to Run the CVD Risk Prediction Project

A step-by-step guide to setting up and running the whole project on a fresh Windows machine: training the models,
running the tests, using the CardioRisk web app, making predictions from the command line, and rebuilding the
screenshot report PDF.

> For what the project does and the results it produces, see [README.md](README.md).

---

## Contents

1. [What you need](#1-what-you-need)
2. [Get the project and set up Python](#2-get-the-project-and-set-up-python)
3. [Put the datasets in place](#3-put-the-datasets-in-place)
4. [Run the unit tests](#4-run-the-unit-tests)
5. [Train and evaluate the models (the pipeline)](#5-train-and-evaluate-the-models-the-pipeline)
6. [Launch the CardioRisk web app](#6-launch-the-cardiorisk-web-app)
7. [Predict for one patient from the command line](#7-predict-for-one-patient-from-the-command-line)
8. [Rebuild the screenshot report PDF (optional)](#8-rebuild-the-screenshot-report-pdf-optional)
9. [Everything in one go](#9-everything-in-one-go)
10. [Project layout](#10-project-layout)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. What you need

| Requirement | Notes |
|---|---|
| **Python 3.10 or newer** | Tested on Python 3.13. Check with `python --version`. |
| **About 1 GB of free disk space** | For the Python packages, models and run outputs. |
| **Google Chrome** | Only needed for step 8 (the PDF report). |
| **Internet access** | Only for installing packages and downloading the datasets. |

All commands below are for **PowerShell** and are run from the project folder (the folder containing this file).
They work the same in a macOS/Linux terminal, except for the `.venv` activation command noted in step 2.

---

## 2. Get the project and set up Python

Open PowerShell and go to the project folder:

```powershell
cd C:\Users\preet\Projects\CVD-project
```

Create a virtual environment so the project's packages stay separate from the rest of your system (recommended, but
optional):

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`. On macOS/Linux, use `source .venv/bin/activate` instead.
If PowerShell refuses to run the activation script, see [Troubleshooting](#11-troubleshooting).

Install the required packages:

```powershell
python -m pip install --upgrade pip
```

```powershell
python -m pip install -r requirements.txt
```

This installs NumPy, pandas, scikit-learn, XGBoost, SHAP, MAPIE, SciPy, Matplotlib, joblib, Streamlit (with Altair)
and pytest. It takes a few minutes the first time.

---

## 3. Put the datasets in place

The project needs six data files in the `data\raw\` folder. **If you received the project with these files already
present, skip to step 4.** Check with:

```powershell
Get-ChildItem data\raw
```

You should see:

| File | Dataset | Role in the project |
|---|---|---|
| `framingham.csv` | Framingham Heart Study teaching set (4,240 patients) | **Training data** (required) |
| `processed.cleveland.data` | UCI Cleveland (303 patients) | External test cohort (required) |
| `heart.dat` | UCI Statlog Heart (270 patients) | External test cohort (required) |
| `processed.hungarian.data` | UCI Hungarian (294 patients) | External test cohort (optional) |
| `processed.switzerland.data` | UCI Switzerland (123 patients) | External test cohort (optional) |
| `processed.va.data` | UCI VA Long Beach (200 patients) | External test cohort (optional) |

### Downloading them

**Framingham** has to be downloaded by hand from Kaggle (a free account is needed):
search Kaggle for *"Framingham heart study dataset"* (`framingham.csv`, 4,240 rows × 16 columns), download it, and
save it as `data\raw\framingham.csv`.

**The five UCI files** can be downloaded with these commands:

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
```

```powershell
$uci = "https://archive.ics.uci.edu/ml/machine-learning-databases"
foreach ($f in "processed.cleveland.data", "processed.hungarian.data", "processed.switzerland.data", "processed.va.data") {
    Invoke-WebRequest "$uci/heart-disease/$f" -OutFile "data\raw\$f"
}
Invoke-WebRequest "$uci/statlog/heart/heart.dat" -OutFile "data\raw\heart.dat"
```

The three optional cohorts are picked up automatically when present. Without them the project still runs, it just
has fewer external hospitals to test on.

---

## 4. Run the unit tests

A quick check that everything is installed correctly (about 15 seconds):

```powershell
python -m pytest -q tests
```

Expected result: `10 passed`. The tests cover the Lifestyle Risk Score, data loading, preprocessing, calibration,
conformal coverage, fairness metrics and the prediction interface.

---

## 5. Train and evaluate the models (the pipeline)

This is the main step. It trains every model, evaluates it, and writes all the results:

```powershell
python -m cvd_framework.pipeline
```

It takes **about 5 minutes** and prints its progress as it goes. It runs three experiments:

| Experiment | What it does |
|---|---|
| **E1** `framingham_full` | Main model: 12 clinical features + Lifestyle Risk Score, trained on Framingham. Used by the web app. |
| **E2** `transfer_harmonised` | The 5 features every dataset shares; the frozen Framingham model is tested on each UCI hospital. |
| **E3** `cleveland_8feature` | The 8 Cleveland features; tested on the other UCI hospitals. |

For each experiment it tunes XGBoost and Logistic Regression, calibrates them, adds conformal uncertainty and risk
ranges, explains them with SHAP, and measures fairness by sex and age group.

### What it produces

| Output | Contents |
|---|---|
| `reports\REPORT.md` | Full written results with tables and figures. **Start here.** |
| `models\*.joblib` | The trained models (one per experiment). The web app and the prediction command load these. |
| `runs\<date-time>_seed42\` | Everything from that run: `metrics.json`, `params.json` (settings and library versions), CSV tables, and a `figures\` folder of PNG charts. |
| `runs\index.csv` | One line per run, so you can compare runs. |

### Useful options

```powershell
python -m cvd_framework.pipeline --quick
```
A fast smoke run (about 2 minutes) with smaller search grids. Good for checking that things work; not for final
results.

```powershell
python -m cvd_framework.pipeline --seed 7
```
Repeat the run with a different random seed (each seed is logged separately).

```powershell
python -m cvd_framework.pipeline --experiments framingham_full
```
Run only some experiments. Choices: `framingham_full`, `transfer_harmonised`, `cleveland_8feature`.

```powershell
python -m cvd_framework.pipeline --conformal-mode shared
```
Use the same rows for calibration and conformal prediction, as worded literally in the paper. The default, `split`,
keeps them separate, which is statistically sounder.

---

## 6. Launch the CardioRisk web app

The app needs the trained models from step 5 (`models\*.joblib`). Start it with:

```powershell
python -m streamlit run app/streamlit_app.py
```

Your browser opens at **http://localhost:8501**. If it doesn't, open that address yourself.
To stop the app, press `Ctrl+C` in the PowerShell window.

### Using the app

Choose a view in the left sidebar:

* **Clinician**
  * Pick an example patient from the **preset** dropdown, or type in your own values. Every change updates the
    results immediately.
  * The top cards show the calibrated 10-year risk, the 90% risk range and the conformal prediction.
  * The tabs below show what drives this patient's risk (SHAP), a **what-if simulator** for blood pressure,
    cholesterol, BMI and glucose, where the patient sits in the population, and how reliable the model is for the
    patient's own subgroups.
* **Patient**
  * A plain-language "N in 100 people like you" summary with an icon grid.
  * One-click "try some changes" scenarios.
  * The five-part Lifestyle Risk Score with its sliders.
* **Researcher**
  * Choose an experiment (E1, E2 or E3) to see the data audit, calibration and ROC curves, conformal coverage,
    fairness, SHAP stability and cross-hospital transfer results.
  * Click a legend entry to highlight that series.

---

## 7. Predict for one patient from the command line

Without the app, you can score a single patient by passing their values as JSON:

```powershell
python -m cvd_framework.predict --json '{\"age\":61,\"male\":1,\"totChol\":260,\"sysBP\":165,\"diaBP\":95,\"BMI\":29,\"heartRate\":80,\"glucose\":110,\"BPMeds\":0,\"prevalentStroke\":0,\"prevalentHyp\":1,\"diabetes\":0,\"smoking_pack_years\":30}'
```

The output includes the calibrated risk, the 90% risk range, the Venn-Abers interval and the conformal prediction
set.

| Field | Meaning | Units / values |
|---|---|---|
| `age` | Age | years |
| `male` | Sex | 1 = male, 0 = female |
| `totChol` | Total cholesterol | mg/dL |
| `sysBP`, `diaBP` | Systolic / diastolic blood pressure | mmHg |
| `BMI` | Body-mass index | kg/m² |
| `heartRate` | Resting heart rate | beats/min |
| `glucose` | Fasting glucose | mg/dL |
| `BPMeds` | On blood-pressure medication | 1 / 0 |
| `prevalentStroke`, `prevalentHyp`, `diabetes` | Prior stroke, hypertension, diabetes | 1 / 0 |
| `smoking_pack_years` | Pack-years smoked (packs per day × years) | number, 0 for non-smokers |

Add `--experiment cleveland_8feature` or `--experiment transfer_harmonised` to use another experiment's model (each
expects its own set of features).

> In PowerShell 5.1 (the Windows default), keep the `\"` escapes as shown. In PowerShell 7 or a macOS/Linux
> terminal, use plain quotes: `--json '{"age":61,"male":1,...}'`.

---

## 8. Rebuild the screenshot report PDF (optional)

`docs\CVD_Project_Output_Snapshots.pdf` is a ready-made document of screenshots and results for the written report.
You only need this step to rebuild it, for example after retraining.

1. Install the browser automation package (once):

   ```powershell
   python -m pip install playwright
   ```

   It drives your installed **Google Chrome**, so you don't need to run `playwright install`.

2. Start the web app (step 6) in one PowerShell window and leave it running.

3. In a **second** PowerShell window (in the project folder, with the virtual environment activated), run:

   ```powershell
   python docs/capture_screens.py
   ```

   ```powershell
   python docs/build_report_pdf.py
   ```

The first command saves 18 app screenshots in `docs\screenshots\`. The second creates terminal snapshots in
`docs\terminal\` and writes the finished PDF to `docs\CVD_Project_Output_Snapshots.pdf`.
If your app runs on a different port, pass it to the first command: `python docs/capture_screens.py --url http://localhost:8502`.

---

## 9. Everything in one go

On a machine where the data is already in `data\raw\`:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m pytest -q tests
```

```powershell
python -m cvd_framework.pipeline
```

```powershell
python -m streamlit run app/streamlit_app.py
```

---

## 10. Project layout

```
CVD-project/
├── HOW_TO_RUN.md            this guide
├── README.md                project overview, design decisions and results
├── requirements.txt         Python packages
├── data/raw/                the six input datasets
├── cvd_framework/           the framework (one module per layer of the paper's architecture)
│   ├── config.py            settings, experiments and feature names
│   ├── data.py              dataset loading and harmonisation
│   ├── lrs.py               Lifestyle Risk Score
│   ├── preprocessing.py     missing-data policy and the 60/20/20 split
│   ├── models.py            XGBoost and Logistic Regression with grid search
│   ├── calibration.py       Platt / isotonic calibration
│   ├── conformal.py         conformal prediction, Venn-Abers, bootstrap risk ranges
│   ├── explain.py           SHAP explanations and stability
│   ├── fairness.py          fairness metrics by sex and age group
│   ├── plots.py             result figures
│   ├── tracking.py          run logging (runs/)
│   ├── report.py            writes reports/REPORT.md
│   ├── pipeline.py          runs everything (step 5)
│   └── predict.py           single-patient prediction (step 7)
├── app/                     CardioRisk web app (step 6)
│   ├── streamlit_app.py     pages and logic
│   ├── charts.py            interactive charts
│   └── ui.py                styling and components
├── tests/                   unit tests (step 4)
├── models/                  trained models (created by step 5)
├── runs/                    per-run results (created by step 5)
├── reports/REPORT.md        results report (created by step 5)
└── docs/                    screenshot scripts and the report PDF (step 8)
```

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | Install Python from python.org and tick **"Add python.exe to PATH"** during installation, then open a new PowerShell window. |
| *"running scripts is disabled on this system"* when activating `.venv` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. Or skip the virtual environment and install the packages directly. |
| `ModuleNotFoundError` (e.g. `xgboost`, `mapie`) | The packages aren't installed in the Python you're using. Activate `.venv` and rerun `python -m pip install -r requirements.txt`. |
| `FileNotFoundError` for a file in `data\raw` | A dataset is missing or misnamed. Check the file names against the table in step 3. |
| The app says the model is not found | Run the pipeline (step 5) first; it creates `models\*.joblib`. |
| `streamlit` is not recognised | Use `python -m streamlit run app/streamlit_app.py` instead of `streamlit run ...`. |
| Port 8501 is already in use | Another copy of the app is running. Close it, or start on another port: `python -m streamlit run app/streamlit_app.py --server.port 8502`. |
| The pipeline is slow | Use `--quick` for a fast check. The full run takes about 5 minutes on a typical laptop. |
| Results differ slightly from the README | Make sure you're using the default seed (42) and the same package versions; `runs\<run>\params.json` records the versions used for each run. |
| `capture_screens.py` can't find Chrome | Install Google Chrome, or run `python -m playwright install chromium` and remove `channel="chrome"` from the two `docs` scripts. |
| `capture_screens.py` times out | Make sure the app is running and reachable at http://localhost:8501 before you start it. |

---

*Research prototype for decision support. Not a medical device and not clinically validated.*
