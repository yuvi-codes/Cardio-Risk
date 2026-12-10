# Fairness-Aware, Uncertainty-Quantified CVD Risk Prediction - Results

Run `20261127-201114_seed42` - seed 42 - conformal mode `split` - alpha 0.1

_Generated automatically by `python -m cvd_framework.pipeline`. Decision-support research prototype - not a medical device._

## 1. Data audit

| dataset | present | rows | columns | prevalence | rows_with_missing |
|---|---|---|---|---|---|
| Framingham Heart Study | True | 4240 | 18 | 0.1519 | 582 |
| UCI Cleveland | True | 303 | 15 | 0.4587 | 6 |
| UCI Statlog (Heart) | True | 270 | 15 | 0.4444 | 0 |
| UCI Hungarian | True | 294 | 15 | 0.3605 | 293 |
| UCI Switzerland | True | 123 | 15 | 0.935 | 123 |
| UCI VA Long Beach | True | 200 | 15 | 0.745 | 199 |


**Integrity finding:** 100% of rows of *statlog* are verbatim duplicates of *cleveland*. Statlog (Heart) is therefore a subset of Cleveland, not an independent population; results on it cannot corroborate Cleveland results as an independent second external cohort (paper Section III-B). Hungarian / Switzerland / VA Long Beach are genuinely independent UCI cohorts with the same 13 attributes.


## E1 - Framingham clinical model with Lifestyle Risk Score (primary)

10-year CHD risk on Framingham; full reliability pipeline (calibration, conformal, SHAP, fairness). Deployed in the app.

**Data.** Framingham Heart Study: 4240 rows -> 4090 after listwise deletion on ['totChol', 'BMI', 'heartRate', 'BPMeds', 'smoking_pack_years']; median-imputed (train-fitted): ['glucose']. Features: `age, totChol, sysBP, diaBP, BMI, heartRate, glucose, LRS, male, BPMeds, prevalentStroke, prevalentHyp, diabetes`.

| partition | n | prevalence |
|---|---|---|
| train | 2454 | 0.1496 |
| calibration | 818 | 0.1491 |
| calibration_fit | 409 | 0.1491 |
| conformal | 409 | 0.1491 |
| holdout | 818 | 0.1491 |


### Discrimination and calibration (holdout)

| model | probabilities | AUC | Brier | ECE | O/E | cal. slope |
|---|---|---|---|---|---|---|
| XGBoost | raw | 0.721 [0.661, 0.768] | 0.115 [0.100, 0.132] | 0.03129 | 0.9835 | 1.241 |
| XGBoost | platt | 0.7205 | 0.1143 | 0.02924 | 0.9324 | 1.085 |
| XGBoost | isotonic | 0.7212 | 0.1149 | 0.03233 | 0.9181 | 0.5201 |
| XGBoost | calibrated (platt) | 0.721 [0.661, 0.768] | 0.114 [0.099, 0.131] | 0.02924 | 0.9324 | 1.085 |
| Logistic Regression | raw | 0.735 [0.679, 0.783] | 0.112 [0.097, 0.129] | 0.02495 | 0.9572 | 1.156 |
| Logistic Regression | platt | 0.7346 | 0.1113 | 0.02091 | 0.9214 | 0.993 |
| Logistic Regression | isotonic | 0.721 | 0.1154 | 0.05085 | 0.8962 | 0.7078 |
| Logistic Regression | calibrated (platt) | 0.735 [0.679, 0.783] | 0.111 [0.097, 0.128] | 0.02091 | 0.9214 | 0.993 |


Calibration method selection (5-fold out-of-fold Brier on the calibration partition):


| model | raw | platt | isotonic | chosen | CV AUC (train) | best params |
|---|---|---|---|---|---|---|
| XGBoost | 0.1153 | 0.1153 | 0.1166 | platt | 0.7154 | {'colsample_bytree': 0.8, 'learning_rate': 0.02, 'max_depth': 2, 'min_child_weight': 5, 'n_estimators': 150, 'reg_lambda': 1.0, 'subsample': 0.8} |
| Logistic Regression | 0.1126 | 0.1127 | 0.114 | platt | 0.7242 | {'C': 0.1, 'penalty': 'l1'} |

![XGBoost reliability](../runs/20261127-201114_seed42/figures/framingham_full__reliability_xgboost.png)


![LR reliability](../runs/20261127-201114_seed42/figures/framingham_full__reliability_logistic_regression.png)


![ROC](../runs/20261127-201114_seed42/figures/framingham_full__roc_holdout.png)



### Uncertainty quantification (alpha = 0.1)

| model | coverage | mean_set_size | frac_singleton | frac_ambiguous | frac_empty | coverage_y1 | coverage_y0 | range mean width | range p90 width | point in range | VA mean width |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.9108 | 1.164 | 0.8362 | 0.1638 | 0 | 0.4016 | 1 | 0.1326 | 0.2428 | 1 | 0.0252 |
| Logistic Regression | 0.9083 | 1.157 | 0.8435 | 0.1565 | 0 | 0.3934 | 0.9986 | 0.0994 | 0.176 | 1 | 0.0261 |


Coverage at several alphas (XGBoost) - the guarantee holds if empirical >= nominal (up to finite-sample noise):


| alpha | nominal | empirical | mean_set_size |
|---|---|---|---|
| 0.05 | 0.95 | 0.9462 | 1.39 |
| 0.1 | 0.9 | 0.9108 | 1.164 |
| 0.15 | 0.85 | 0.8484 | 0.9878 |
| 0.2 | 0.8 | 0.8056 | 0.9181 |
| 0.25 | 0.75 | 0.7763 | 0.8704 |
| 0.3 | 0.7 | 0.7384 | 0.8252 |
| 0.35 | 0.65 | 0.6724 | 0.7359 |

![coverage](../runs/20261127-201114_seed42/figures/framingham_full__coverage_curve.png)



### Fairness: unequal accuracy *and* unequal confidence


**XGBoost** (decision threshold 0.1427, Youden J on calibration partition)


_By sex_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| female | 460 | 0.1283 | 0.75 | 0.7119 | 0.3915 | 0.9239 | 0.1326 | 0.1223 | 0.0204 |
| male | 358 | 0.176 | 0.6745 | 0.7937 | 0.5492 | 0.8939 | 0.2039 | 0.1458 | 0.0313 |


Gaps (95% bootstrap CI): equal opportunity gap 0.0818 [0.0051, 0.2421]; fpr gap 0.1576 [0.0787, 0.2267]; equalized odds gap 0.1576 [0.0835, 0.2495]; coverage gap 0.0301 [0.0019, 0.0705]; ambiguous rate gap 0.0713 [0.0254, 0.1204]; range width ratio 1.1919 [1.104, 1.2767]. Risk-range width difference: Mann-Whitney U p = 1.07e-10.


_By age_band_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| <50 | 421 | 0.0855 | 0.628 | 0.2778 | 0.1221 | 0.9192 | 0.0214 | 0.0905 | 0.0119 |
| 50-59 | 255 | 0.1529 | 0.6239 | 0.8974 | 0.8333 | 0.9137 | 0.2431 | 0.1556 | 0.0284 |
| >=60 | 142 | 0.331 | 0.7325 | 1 | 0.9684 | 0.8803 | 0.4437 | 0.2159 | 0.0589 |


Gaps (95% bootstrap CI): equal opportunity gap 0.7222 [0.5714, 0.8696]; fpr gap 0.8463 [0.7994, 0.8898]; equalized odds gap 0.8463 [0.7994, 0.8946]; coverage gap 0.039 [0.0075, 0.1075]; ambiguous rate gap 0.4223 [0.3463, 0.5085]; range width ratio 2.3844 [2.1844, 2.6009]. Risk-range width difference: Kruskal-Wallis H p = 1.76e-79.


![fairness](../runs/20261127-201114_seed42/figures/framingham_full__fairness_xgboost.png)



**Logistic Regression** (decision threshold 0.178, Youden J on calibration partition)


_By sex_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| female | 460 | 0.1283 | 0.7697 | 0.5932 | 0.2145 | 0.9217 | 0.1239 | 0.09 | 0.0244 |
| male | 358 | 0.176 | 0.6817 | 0.5873 | 0.3525 | 0.8911 | 0.1983 | 0.1114 | 0.0283 |


Gaps (95% bootstrap CI): equal opportunity gap 0.0059 [0.0029, 0.1822]; fpr gap 0.1381 [0.0818, 0.2011]; equalized odds gap 0.1381 [0.0873, 0.2065]; coverage gap 0.0307 [0.0015, 0.0701]; ambiguous rate gap 0.0744 [0.0277, 0.1246]; range width ratio 1.237 [1.1452, 1.3361]. Risk-range width difference: Mann-Whitney U p = 2.87e-15.


_By age_band_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| <50 | 421 | 0.0855 | 0.6681 | 0.0833 | 0.0442 | 0.9169 | 0.0119 | 0.0652 | 0.0153 |
| 50-59 | 255 | 0.1529 | 0.641 | 0.5641 | 0.4167 | 0.8941 | 0.1843 | 0.114 | 0.0289 |
| >=60 | 142 | 0.331 | 0.7247 | 1 | 0.8737 | 0.9085 | 0.5352 | 0.1745 | 0.0534 |


Gaps (95% bootstrap CI): equal opportunity gap 0.9167 [0.8274, 1.0]; fpr gap 0.8295 [0.7544, 0.8924]; equalized odds gap 0.9167 [0.8399, 1.0]; coverage gap 0.0227 [0.0091, 0.0768]; ambiguous rate gap 0.5233 [0.4507, 0.6057]; range width ratio 2.677 [2.4526, 2.9071]. Risk-range width difference: Kruskal-Wallis H p = 1.15e-99.


![fairness](../runs/20261127-201114_seed42/figures/framingham_full__fairness_logistic_regression.png)



### Explainability (SHAP)

![SHAP holdout](../runs/20261127-201114_seed42/figures/framingham_full__shap_beeswarm_holdout.png)


**Stability** over 10 bootstrap resamples: top-5 = Age, Systolic blood pressure, Lifestyle Risk Score, Male sex, Total cholesterol; mean rank variance 0.0; same top-5 set in 100% of resamples -> **stable**.


| feature | full_sample_rank | mean_rank | rank_variance | min_rank | max_rank |
|---|---|---|---|---|---|
| Age | 1 | 1 | 0 | 1 | 1 |
| Systolic blood pressure | 2 | 2 | 0 | 2 | 2 |
| Lifestyle Risk Score | 3 | 3 | 0 | 3 | 3 |
| Male sex | 4 | 4 | 0 | 4 | 4 |
| Total cholesterol | 5 | 5 | 0 | 5 | 5 |
| Glucose | 6 | 6 | 0 | 6 | 6 |
| Hypertension | 7 | 7.4 | 0.2667 | 7 | 8 |
| Diastolic blood pressure | 8 | 7.6 | 0.2667 | 7 | 8 |
| Body-mass index | 9 | 9 | 0 | 9 | 9 |
| Resting heart rate | 10 | 10 | 0 | 10 | 10 |

![stability](../runs/20261127-201114_seed42/figures/framingham_full__shap_stability.png)



**Representative patients** (local explanations):


- *highest risk*: risk 59.6% (90% range 33.3%-72.8%), outcome 1. Drivers: Systolic blood pressure=177.5 (+0.6601); Glucose=123.0 (+0.5768); Age=61.0 (+0.4295); Male sex=1.0 (+0.1917)

- *lowest risk*: risk 3.6% (90% range 1.3%-6.4%), outcome 0. Drivers: Age=36.0 (-0.8193); Lifestyle Risk Score=0.075 (-0.1839); Systolic blood pressure=118.0 (-0.1428); Total cholesterol=180.0 (-0.1009)

- *near threshold*: risk 14.3% (90% range 9.1%-18.1%), outcome 0. Drivers: Age=54.0 (+0.2506); Lifestyle Risk Score=0.0 (-0.1361); Male sex=0.0 (-0.0995); Systolic blood pressure=142.5 (-0.0934)

- *widest interval*: risk 51.9% (90% range 32.1%-86.5%), outcome 1. Drivers: Glucose=256.0 (+0.5951); Systolic blood pressure=200.0 (+0.5383); Age=61.0 (+0.4331); Male sex=0.0 (-0.1412)


![highest_risk](../runs/20261127-201114_seed42/figures/framingham_full__waterfall_highest_risk.png)

![lowest_risk](../runs/20261127-201114_seed42/figures/framingham_full__waterfall_lowest_risk.png)

![near_threshold](../runs/20261127-201114_seed42/figures/framingham_full__waterfall_near_threshold.png)

![widest_interval](../runs/20261127-201114_seed42/figures/framingham_full__waterfall_widest_interval.png)



_Runtime: 84.1 s_


## E2 - Frozen cross-dataset transfer (Framingham -> Cleveland / Statlog)

Trained on Framingham using the 5 features shared with the UCI cohorts, then applied frozen (no retraining / recalibration).

**Data.** Framingham (harmonised features): 4240 rows -> 4190 after listwise deletion on ['totChol']; median-imputed (train-fitted): none. Features: `age, sysBP, totChol, sex, high_fbs`.

| partition | n | prevalence |
|---|---|---|
| train | 2514 | 0.1516 |
| calibration | 838 | 0.1516 |
| calibration_fit | 419 | 0.1527 |
| conformal | 419 | 0.1504 |
| holdout | 838 | 0.1516 |


### Discrimination and calibration (holdout)

| model | probabilities | AUC | Brier | ECE | O/E | cal. slope |
|---|---|---|---|---|---|---|
| XGBoost | raw | 0.710 [0.659, 0.757] | 0.120 [0.106, 0.136] | 0.02987 | 1.037 | 1.071 |
| XGBoost | platt | 0.7104 | 0.1213 | 0.03161 | 0.9871 | 0.754 |
| XGBoost | isotonic | 0.7006 | 0.1266 | 0.04318 | 0.9974 | 0.1919 |
| XGBoost | calibrated (platt) | 0.710 [0.659, 0.757] | 0.121 [0.107, 0.137] | 0.03161 | 0.9871 | 0.754 |
| Logistic Regression | raw | 0.727 [0.675, 0.770] | 0.117 [0.104, 0.133] | 0.02815 | 1.032 | 0.9717 |
| Logistic Regression | platt | 0.7269 | 0.1173 | 0.02871 | 0.9628 | 0.9443 |
| Logistic Regression | isotonic | 0.7204 | 0.1211 | 0.05645 | 0.9482 | 0.5633 |
| Logistic Regression | calibrated (platt) | 0.727 [0.675, 0.770] | 0.117 [0.104, 0.133] | 0.02871 | 0.9628 | 0.9443 |


Calibration method selection (5-fold out-of-fold Brier on the calibration partition):


| model | raw | platt | isotonic | chosen | CV AUC (train) | best params |
|---|---|---|---|---|---|---|
| XGBoost | 0.113 | 0.1117 | 0.1177 | platt | 0.7318 | {'colsample_bytree': 0.8, 'learning_rate': 0.02, 'max_depth': 2, 'min_child_weight': 1, 'n_estimators': 150, 'reg_lambda': 1.0, 'subsample': 0.8} |
| Logistic Regression | 0.1145 | 0.115 | 0.1204 | platt | 0.7331 | {'C': 1.0, 'penalty': 'l1'} |

![XGBoost reliability](../runs/20261127-201114_seed42/figures/transfer_harmonised__reliability_xgboost.png)


![LR reliability](../runs/20261127-201114_seed42/figures/transfer_harmonised__reliability_logistic_regression.png)


![ROC](../runs/20261127-201114_seed42/figures/transfer_harmonised__roc_holdout.png)



### Uncertainty quantification (alpha = 0.1)

| model | coverage | mean_set_size | frac_singleton | frac_ambiguous | frac_empty | coverage_y1 | coverage_y0 | range mean width | range p90 width | point in range | VA mean width |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.932 | 1.266 | 0.7339 | 0.2661 | 0 | 0.5512 | 1 | 0.1156 | 0.2021 | 1 | 0.0325 |
| Logistic Regression | 0.9272 | 1.243 | 0.7566 | 0.2434 | 0 | 0.5197 | 1 | 0.0781 | 0.1282 | 1 | 0.0318 |


Coverage at several alphas (XGBoost) - the guarantee holds if empirical >= nominal (up to finite-sample noise):


| alpha | nominal | empirical | mean_set_size |
|---|---|---|---|
| 0.05 | 0.95 | 0.9642 | 1.524 |
| 0.1 | 0.9 | 0.932 | 1.266 |
| 0.15 | 0.85 | 0.8783 | 1.089 |
| 0.2 | 0.8 | 0.8055 | 0.9379 |
| 0.25 | 0.75 | 0.7363 | 0.8353 |
| 0.3 | 0.7 | 0.685 | 0.7637 |
| 0.35 | 0.65 | 0.6456 | 0.7088 |

![coverage](../runs/20261127-201114_seed42/figures/transfer_harmonised__coverage_curve.png)



### Fairness: unequal accuracy *and* unequal confidence


**XGBoost** (decision threshold 0.2483, Youden J on calibration partition)


_By sex_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| female | 461 | 0.128 | 0.7342 | 0.2373 | 0.0771 | 0.9284 | 0.1649 | 0.0995 | 0.0294 |
| male | 377 | 0.1804 | 0.6766 | 0.4559 | 0.2168 | 0.9363 | 0.3899 | 0.1353 | 0.0364 |


Gaps (95% bootstrap CI): equal opportunity gap 0.2186 [0.0577, 0.3861]; fpr gap 0.1397 [0.0843, 0.191]; equalized odds gap 0.2186 [0.1166, 0.3861]; coverage gap 0.0079 [0.0005, 0.0405]; ambiguous rate gap 0.2251 [0.1548, 0.2873]; range width ratio 1.3599 [1.2537, 1.4825]. Risk-range width difference: Mann-Whitney U p = 1.74e-19.


_By age_band_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| <50 | 447 | 0.0783 | 0.6104 | 0.1143 | 0.0316 | 0.9351 | 0.0671 | 0.0859 | 0.0251 |
| 50-59 | 245 | 0.1837 | 0.6146 | 0.3556 | 0.215 | 0.9184 | 0.351 | 0.1319 | 0.0339 |
| >=60 | 146 | 0.3219 | 0.5885 | 0.5319 | 0.4242 | 0.9452 | 0.7329 | 0.1788 | 0.0531 |


Gaps (95% bootstrap CI): equal opportunity gap 0.4176 [0.2325, 0.5834]; fpr gap 0.3927 [0.293, 0.4939]; equalized odds gap 0.4176 [0.3485, 0.5834]; coverage gap 0.0268 [0.0075, 0.0763]; ambiguous rate gap 0.6658 [0.5969, 0.7393]; range width ratio 2.0811 [1.8881, 2.2738]. Risk-range width difference: Kruskal-Wallis H p = 8.65e-67.


![fairness](../runs/20261127-201114_seed42/figures/transfer_harmonised__fairness_xgboost.png)



**Logistic Regression** (decision threshold 0.1836, Youden J on calibration partition)


_By sex_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| female | 461 | 0.128 | 0.7393 | 0.5424 | 0.1517 | 0.9219 | 0.1518 | 0.0684 | 0.029 |
| male | 377 | 0.1804 | 0.7002 | 0.6912 | 0.3722 | 0.9337 | 0.3554 | 0.09 | 0.0353 |


Gaps (95% bootstrap CI): equal opportunity gap 0.1488 [0.0252, 0.3011]; fpr gap 0.2204 [0.1584, 0.2808]; equalized odds gap 0.2204 [0.1634, 0.3108]; coverage gap 0.0118 [0.0003, 0.0475]; ambiguous rate gap 0.2036 [0.1455, 0.2583]; range width ratio 1.3152 [1.2259, 1.4326]. Risk-range width difference: Mann-Whitney U p = 9.68e-34.


_By age_band_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| <50 | 447 | 0.0783 | 0.6507 | 0.2 | 0.0534 | 0.9329 | 0.0403 | 0.0613 | 0.0224 |
| 50-59 | 245 | 0.1837 | 0.629 | 0.6 | 0.37 | 0.902 | 0.298 | 0.0806 | 0.0318 |
| >=60 | 146 | 0.3219 | 0.5979 | 0.9574 | 0.8081 | 0.9521 | 0.774 | 0.1256 | 0.0606 |


Gaps (95% bootstrap CI): equal opportunity gap 0.7574 [0.5997, 0.8968]; fpr gap 0.7547 [0.6767, 0.8218]; equalized odds gap 0.7574 [0.7008, 0.8968]; coverage gap 0.05 [0.0118, 0.1048]; ambiguous rate gap 0.7337 [0.6578, 0.8019]; range width ratio 2.0487 [1.8929, 2.2457]. Risk-range width difference: Kruskal-Wallis H p = 6.28e-69.


![fairness](../runs/20261127-201114_seed42/figures/transfer_harmonised__fairness_logistic_regression.png)



### Explainability (SHAP)

![SHAP holdout](../runs/20261127-201114_seed42/figures/transfer_harmonised__shap_beeswarm_holdout.png)


**Stability** over 10 bootstrap resamples: top-5 = Age, Systolic blood pressure, Male sex, Fasting blood sugar > 120 mg/dl, Total cholesterol; mean rank variance 0.04; same top-5 set in 100% of resamples -> **stable**.


| feature | full_sample_rank | mean_rank | rank_variance | min_rank | max_rank |
|---|---|---|---|---|---|
| Age | 1 | 1 | 0 | 1 | 1 |
| Systolic blood pressure | 2 | 2 | 0 | 2 | 2 |
| Male sex | 3 | 3 | 0 | 3 | 3 |
| Fasting blood sugar > 120 mg/dl | 4 | 4.1 | 0.1 | 4 | 5 |
| Total cholesterol | 5 | 4.9 | 0.1 | 4 | 5 |

![stability](../runs/20261127-201114_seed42/figures/transfer_harmonised__shap_stability.png)



**Representative patients** (local explanations):


- *highest risk*: risk 78.5% (90% range 58.2%-87.7%), outcome 1. Drivers: Fasting blood sugar > 120 mg/dl=1.0 (+0.8449); Systolic blood pressure=177.0 (+0.7179); Male sex=1.0 (+0.2972); Age=52.0 (+0.2912)

- *lowest risk*: risk 3.1% (90% range 1.1%-6.0%), outcome 0. Drivers: Age=41.0 (-0.7663); Systolic blood pressure=108.0 (-0.2976); Male sex=0.0 (-0.1314); Fasting blood sugar > 120 mg/dl=0.0 (-0.029)

- *near threshold*: risk 24.8% (90% range 17.6%-31.6%), outcome 1. Drivers: Male sex=1.0 (+0.2496); Age=52.0 (+0.1874); Systolic blood pressure=145.0 (+0.0603); Fasting blood sugar > 120 mg/dl=0.0 (-0.0384)

- *widest interval*: risk 36.7% (90% range 17.8%-62.4%), outcome 0. Drivers: Total cholesterol=453.0 (+0.5401); Systolic blood pressure=158.0 (+0.3987); Age=42.0 (-0.3094); Male sex=1.0 (+0.2364)


![highest_risk](../runs/20261127-201114_seed42/figures/transfer_harmonised__waterfall_highest_risk.png)

![lowest_risk](../runs/20261127-201114_seed42/figures/transfer_harmonised__waterfall_lowest_risk.png)

![near_threshold](../runs/20261127-201114_seed42/figures/transfer_harmonised__waterfall_near_threshold.png)

![widest_interval](../runs/20261127-201114_seed42/figures/transfer_harmonised__waterfall_widest_interval.png)



### Frozen cross-dataset transfer (no retraining, no recalibration)


Frozen calibrated XGBoost:

| cohort | n | prevalence | AUC | Brier | ECE | O/E | conformal coverage | range width | missing data |
|---|---|---|---|---|---|---|---|---|---|
| Development holdout | 838 | 0.1516 | 0.710 [0.659, 0.757] | 0.1213 | 0.03161 | 0.9871 | 0.932 | 0.1156 | - |
| UCI Cleveland | 303 | 0.4587 | 0.668 [0.608, 0.733] | 0.2857 | 0.219 | 1.863 | 0.835 | 0.1743 | listwise deletion |
| UCI Statlog (Heart) | 270 | 0.4444 | 0.661 [0.595, 0.726] | 0.2821 | 0.2131 | 1.809 | 0.8444 | 0.1734 | listwise deletion |
| UCI Hungarian | 262 | 0.3779 | 0.678 [0.609, 0.740] | 0.2509 | 0.1951 | 2.068 | 0.813 | 0.1421 | listwise deletion |
| UCI Switzerland | 123 | 0.935 | 0.561 [0.305, 0.794] | 0.5681 | 0.6994 | 3.97 | 0.5528 | 0.1525 | frozen train-median imputation (totChol never recorded) |
| UCI VA Long Beach | 100 | 0.78 | 0.609 [0.451, 0.751] | 0.3283 | 0.3729 | 1.916 | 0.9 | 0.2522 | listwise deletion |


Fraction of missing values filled with frozen training medians (results on these cohorts measure deployment under incomplete data, not the model at full information):

| cohort | sysBP | totChol | high_fbs |
|---|---|---|---|
| UCI Switzerland | 0.016 | 1 | 0.61 |


Frozen calibrated Logistic Regression:

| cohort | LR AUC | LR Brier | LR coverage |
|---|---|---|---|
| UCI Cleveland | 0.6732 | 0.2791 | 0.8416 |
| UCI Statlog (Heart) | 0.6654 | 0.2762 | 0.8481 |
| UCI Hungarian | 0.6821 | 0.2508 | 0.7901 |
| UCI Switzerland | 0.5554 | 0.5428 | 0.5772 |
| UCI VA Long Beach | 0.6218 | 0.3145 | 0.9 |


Covariate shift (standardised mean difference vs. development training data):


| cohort | age | sysBP | totChol | sex | high_fbs |
|---|---|---|---|---|---|
| UCI Cleveland | 0.528 | -0.063 | 0.193 | 0.515 | 0.451 |
| UCI Statlog (Heart) | 0.526 | -0.08 | 0.254 | 0.51 | 0.45 |
| UCI Hungarian | -0.237 | -0.015 | 0.207 | 0.649 | 0.224 |
| UCI Switzerland | 0.628 | -0.123 | 0 | 1.215 | 0.325 |
| UCI VA Long Beach | 1.219 | 0.164 | 0.026 | 1.352 | 0.959 |


**Named driver of generalisation failure (largest SHAP attribution shift):** `Fasting blood sugar > 120 mg/dl` (mean |shift| in attribution share 0.0976).


| feature | Framingham (harmonised features) holdout | UCI Cleveland (frozen) | UCI Statlog (Heart) (frozen) | UCI Hungarian (frozen) | UCI Switzerland (frozen) | UCI VA Long Beach (frozen) | rank_Framingham (harmonised features) holdout | shift_UCI Cleveland (frozen) | rank_UCI Cleveland (frozen) | shift_UCI Statlog (Heart) (frozen) | rank_UCI Statlog (Heart) (frozen) | shift_UCI Hungarian (frozen) | rank_UCI Hungarian (frozen) | shift_UCI Switzerland (frozen) | rank_UCI Switzerland (frozen) | shift_UCI VA Long Beach (frozen) | rank_UCI VA Long Beach (frozen) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Age | 0.4397 | 0.3998 | 0.3978 | 0.377 | 0.4103 | 0.3516 | 1 | -0.0399 | 1 | -0.0419 | 1 | -0.0627 | 1 | -0.0294 | 1 | -0.0881 | 1 |
| Systolic blood pressure | 0.2676 | 0.215 | 0.2153 | 0.2567 | 0.2687 | 0.1767 | 2 | -0.0526 | 2 | -0.0523 | 2 | -0.0109 | 2 | 0.0012 | 2 | -0.0909 | 3 |
| Male sex | 0.1934 | 0.1857 | 0.1859 | 0.2036 | 0.2087 | 0.1659 | 3 | -0.0078 | 3 | -0.0075 | 3 | 0.0102 | 3 | 0.0153 | 3 | -0.0276 | 4 |
| Fasting blood sugar > 120 mg/dl | 0.0525 | 0.1551 | 0.1563 | 0.0992 | 0.0707 | 0.2693 | 4 | 0.1026 | 4 | 0.1038 | 4 | 0.0467 | 4 | 0.0182 | 4 | 0.2168 | 2 |
| Total cholesterol | 0.0468 | 0.0444 | 0.0446 | 0.0635 | 0.0415 | 0.0366 | 5 | -0.0024 | 5 | -0.0022 | 5 | 0.0167 | 5 | -0.0053 | 5 | -0.0101 | 5 |

![cross-dataset SHAP](../runs/20261127-201114_seed42/figures/transfer_harmonised__shap_cross_dataset.png)


![cross-dataset reliability](../runs/20261127-201114_seed42/figures/transfer_harmonised__reliability_cross_dataset.png)


![cross-dataset ROC](../runs/20261127-201114_seed42/figures/transfer_harmonised__roc_cross_dataset.png)



_Runtime: 75.7 s_


## E3 - Cleveland eight-feature model (Section III-C feature set)

Age, sex, chest pain type, max heart rate, exercise angina, ST depression, ST slope, major vessels.

**Data.** UCI Cleveland: 303 rows -> 299 after listwise deletion on ['ca']; median-imputed (train-fitted): none. Features: `age, thalach, oldpeak, ca, sex, exang, cp, slope`.

| partition | n | prevalence |
|---|---|---|
| train | 179 | 0.4581 |
| calibration | 60 | 0.4667 |
| calibration_fit | 30 | 0.4667 |
| conformal | 30 | 0.4667 |
| holdout | 60 | 0.4667 |


### Discrimination and calibration (holdout)

| model | probabilities | AUC | Brier | ECE | O/E | cal. slope |
|---|---|---|---|---|---|---|
| XGBoost | raw | 0.974 [0.935, 0.999] | 0.081 [0.048, 0.117] | 0.1059 | 1.097 | 1.743 |
| XGBoost | platt | 0.9743 | 0.09879 | 0.196 | 1.028 | 3.246 |
| XGBoost | isotonic | 0.9275 | 0.1069 | 0.06613 | 1.036 | 22.24 |
| XGBoost | calibrated (isotonic) | 0.927 [0.875, 0.969] | 0.107 [0.078, 0.137] | 0.06613 | 1.036 | 22.24 |
| Logistic Regression | raw | 0.951 [0.894, 0.992] | 0.087 [0.050, 0.129] | 0.09091 | 0.9984 | 1.463 |
| Logistic Regression | platt | 0.9509 | 0.1075 | 0.1611 | 1.001 | 2.667 |
| Logistic Regression | isotonic | 0.9526 | 0.08776 | 0.09211 | 0.9274 | 2.137 |
| Logistic Regression | calibrated (platt) | 0.951 [0.894, 0.992] | 0.107 [0.076, 0.137] | 0.1611 | 1.001 | 2.667 |


Calibration method selection (5-fold out-of-fold Brier on the calibration partition):


| model | raw | platt | isotonic | chosen | CV AUC (train) | best params |
|---|---|---|---|---|---|---|
| XGBoost | 0.2003 | 0.1879 | 0.1802 | isotonic | 0.8915 | {'colsample_bytree': 0.8, 'learning_rate': 0.06, 'max_depth': 3, 'min_child_weight': 5, 'n_estimators': 150, 'reg_lambda': 1.0, 'subsample': 0.8} |
| Logistic Regression | 0.1907 | 0.1985 | 0.243 | platt | 0.9006 | {'C': 1.0, 'penalty': 'l1'} |

![XGBoost reliability](../runs/20261127-201114_seed42/figures/cleveland_8feature__reliability_xgboost.png)


![LR reliability](../runs/20261127-201114_seed42/figures/cleveland_8feature__reliability_logistic_regression.png)


![ROC](../runs/20261127-201114_seed42/figures/cleveland_8feature__roc_holdout.png)



### Uncertainty quantification (alpha = 0.1)

| model | coverage | mean_set_size | frac_singleton | frac_ambiguous | frac_empty | coverage_y1 | coverage_y0 | range mean width | range p90 width | point in range | VA mean width |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 1 | 1.383 | 0.6167 | 0.3833 | 0 | 1 | 1 | 0.4367 | 0.6648 | 1 | 0.1816 |
| Logistic Regression | 0.95 | 1.183 | 0.8167 | 0.1833 | 0 | 0.9286 | 0.9688 | 0.3967 | 0.5102 | 1 | 0.2261 |


Coverage at several alphas (XGBoost) - the guarantee holds if empirical >= nominal (up to finite-sample noise):


| alpha | nominal | empirical | mean_set_size |
|---|---|---|---|
| 0.05 | 0.95 | 1 | 1.383 |
| 0.1 | 0.9 | 1 | 1.383 |
| 0.15 | 0.85 | 1 | 1.383 |
| 0.2 | 0.8 | 1 | 1.383 |
| 0.25 | 0.75 | 1 | 1.383 |
| 0.3 | 0.7 | 1 | 1.383 |
| 0.35 | 0.65 | 1 | 1.383 |

![coverage](../runs/20261127-201114_seed42/figures/cleveland_8feature__coverage_curve.png)



### Fairness: unequal accuracy *and* unequal confidence


**XGBoost** (decision threshold 0.5, Youden J on calibration partition)


_By sex_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| female | 17 | 0.2353 | 0.9423 | 1 | 0.2308 | 1 | 0.2941 | 0.3525 | 0.1402 |
| male | 43 | 0.5581 | 0.9123 | 1 | 0.5263 | 1 | 0.4186 | 0.47 | 0.198 |


Gaps (95% bootstrap CI): equal opportunity gap 0.0 [0.0, 0.0]; fpr gap 0.2955 [0.0298, 0.5855]; equalized odds gap 0.2955 [0.0298, 0.5855]; coverage gap 0.0 [0.0, 0.0]; ambiguous rate gap 0.1245 [0.0026, 0.3753]; range width ratio 1.3336 [1.0392, 2.0944]. Risk-range width difference: Mann-Whitney U p = 0.158.


_By age_band_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| <50 | 21 | 0.2381 | 0.8875 | 1 | 0.375 | 1 | 0.4286 | 0.3922 | 0.1724 |
| 50-59 | 27 | 0.5185 | 0.9313 | 1 | 0.3846 | 1 | 0.3704 | 0.451 | 0.1699 |
| >=60 | 12 | 0.75 | 0.9259 | 1 | 0.6667 | 1 | 0.3333 | 0.4825 | 0.2242 |


Gaps (95% bootstrap CI): equal opportunity gap 0.0 [0.0, 0.0]; fpr gap 0.2917 [0.0713, 0.8362]; equalized odds gap 0.2917 [0.0713, 0.8362]; coverage gap 0.0 [0.0, 0.0]; ambiguous rate gap 0.0952 [0.045, 0.4237]; range width ratio 1.2302 [1.0659, 1.7922]. Risk-range width difference: Kruskal-Wallis H p = 0.347.


![fairness](../runs/20261127-201114_seed42/figures/cleveland_8feature__fairness_xgboost.png)



**Logistic Regression** (decision threshold 0.4342, Youden J on calibration partition)


_By sex_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| female | 17 | 0.2353 | 1 | 1 | 0.0769 | 1 | 0.1765 | 0.3494 | 0.2241 |
| male | 43 | 0.5581 | 0.9232 | 0.9167 | 0.1579 | 0.9302 | 0.186 | 0.4155 | 0.2268 |


Gaps (95% bootstrap CI): equal opportunity gap 0.0833 [0.0, 0.2102]; fpr gap 0.081 [0.0026, 0.2925]; equalized odds gap 0.0833 [0.0373, 0.2925]; coverage gap 0.0698 [0.0, 0.1523]; ambiguous rate gap 0.0096 [0.003, 0.25]; range width ratio 1.1891 [1.0434, 1.3496]. Risk-range width difference: Mann-Whitney U p = 0.00503.


_By age_band_


| group | n | prevalence | auc | TPR | FPR | coverage | ambiguous_rate | mean_range_width | mean_va_width |
|---|---|---|---|---|---|---|---|---|---|
| <50 | 21 | 0.2381 | 0.9875 | 1 | 0.125 | 1 | 0.1429 | 0.3778 | 0.2334 |
| 50-59 | 27 | 0.5185 | 0.9615 | 0.9286 | 0.0769 | 0.963 | 0.2222 | 0.3925 | 0.2214 |
| >=60 | 12 | 0.75 | 0.7778 | 0.8889 | 0.3333 | 0.8333 | 0.1667 | 0.4393 | 0.2238 |


Gaps (95% bootstrap CI): equal opportunity gap 0.1111 [0.0, 0.3333]; fpr gap 0.2564 [0.0556, 1.0]; equalized odds gap 0.2564 [0.0837, 1.0]; coverage gap 0.1667 [0.0, 0.4337]; ambiguous rate gap 0.0794 [0.0319, 0.3333]; range width ratio 1.1626 [1.0509, 1.4029]. Risk-range width difference: Kruskal-Wallis H p = 0.29.


![fairness](../runs/20261127-201114_seed42/figures/cleveland_8feature__fairness_logistic_regression.png)



### Explainability (SHAP)

![SHAP holdout](../runs/20261127-201114_seed42/figures/cleveland_8feature__shap_beeswarm_holdout.png)


**Stability** over 10 bootstrap resamples: top-5 = Chest pain type = 4.0, Number of major vessels (fluoroscopy), Male sex, Age, ST segment slope = 1.0; mean rank variance 0.0; same top-5 set in 100% of resamples -> **stable**.


| feature | full_sample_rank | mean_rank | rank_variance | min_rank | max_rank |
|---|---|---|---|---|---|
| Chest pain type = 4.0 | 1 | 1 | 0 | 1 | 1 |
| Number of major vessels (fluoroscopy) | 2 | 2 | 0 | 2 | 2 |
| Male sex | 3 | 3 | 0 | 3 | 3 |
| Age | 4 | 4 | 0 | 4 | 4 |
| ST segment slope = 1.0 | 5 | 5 | 0 | 5 | 5 |
| Exercise-induced angina | 6 | 6.4 | 0.2667 | 6 | 7 |
| Maximum heart rate achieved | 7 | 6.6 | 0.2667 | 6 | 7 |
| ST depression (exercise) | 8 | 8 | 0 | 8 | 8 |
| ST segment slope = 2.0 | 9 | 9.3 | 0.2333 | 9 | 10 |
| Chest pain type = 3.0 | 10 | 9.7 | 0.2333 | 9 | 10 |

![stability](../runs/20261127-201114_seed42/figures/cleveland_8feature__shap_stability.png)



**Representative patients** (local explanations):


- *highest risk*: risk 100.0% (90% range 60.6%-100.0%), outcome 1. Drivers: Chest pain type = 4.0=1.0 (+1.1277); Number of major vessels (fluoroscopy)=3.0 (+0.9987); Male sex=1.0 (+0.523); Age=58.0 (+0.5219)

- *lowest risk*: risk 0.0% (90% range 0.0%-29.5%), outcome 0. Drivers: Chest pain type = 4.0=0.0 (-1.1343); Number of major vessels (fluoroscopy)=0.0 (-0.6151); Age=41.0 (-0.4726); Male sex=1.0 (+0.4402)

- *near threshold*: risk 50.0% (90% range 0.0%-62.5%), outcome 0. Drivers: Chest pain type = 4.0=1.0 (+1.0699); Male sex=0.0 (-0.7794); Number of major vessels (fluoroscopy)=0.0 (-0.6869); Age=49.0 (-0.3835)

- *widest interval*: risk 50.0% (90% range 0.0%-74.7%), outcome 0. Drivers: Chest pain type = 4.0=0.0 (-1.3981); Number of major vessels (fluoroscopy)=2.0 (+0.9961); Male sex=1.0 (+0.4939); Age=42.0 (-0.4525)


![highest_risk](../runs/20261127-201114_seed42/figures/cleveland_8feature__waterfall_highest_risk.png)

![lowest_risk](../runs/20261127-201114_seed42/figures/cleveland_8feature__waterfall_lowest_risk.png)

![near_threshold](../runs/20261127-201114_seed42/figures/cleveland_8feature__waterfall_near_threshold.png)

![widest_interval](../runs/20261127-201114_seed42/figures/cleveland_8feature__waterfall_widest_interval.png)



### Frozen cross-dataset transfer (no retraining, no recalibration)

| cohort | status | detail |
|---|---|---|
| UCI Statlog (Heart) | excluded | 100% of UCI Statlog (Heart) records are verbatim copies of UCI Cleveland records used for training - not an independent external set (data leakage). |


Frozen calibrated XGBoost:

| cohort | n | prevalence | AUC | Brier | ECE | O/E | conformal coverage | range width | missing data |
|---|---|---|---|---|---|---|---|---|---|
| Development holdout | 60 | 0.4667 | 0.927 [0.875, 0.969] | 0.1069 | 0.06613 | 1.036 | 1 | 0.4367 | - |
| UCI Hungarian | 294 | 0.3605 | 0.813 [0.765, 0.860] | 0.1761 | 0.2415 | 0.8165 | 0.9626 | 0.5389 | frozen train-median imputation |
| UCI Switzerland | 123 | 0.935 | 0.660 [0.494, 0.823] | 0.1915 | 0.3493 | 1.596 | 0.9837 | 0.587 | frozen train-median imputation |
| UCI VA Long Beach | 200 | 0.745 | 0.663 [0.580, 0.743] | 0.2036 | 0.1468 | 1.245 | 0.93 | 0.5755 | frozen train-median imputation |


Fraction of missing values filled with frozen training medians (results on these cohorts measure deployment under incomplete data, not the model at full information):

| cohort | thalach | ca | exang | slope | oldpeak |
|---|---|---|---|---|---|
| UCI Hungarian | 0.003 | 0.99 | 0.003 | 0.646 | - |
| UCI Switzerland | 0.008 | 0.959 | 0.008 | 0.138 | 0.049 |
| UCI VA Long Beach | 0.265 | 0.99 | 0.265 | 0.51 | 0.28 |


Frozen calibrated Logistic Regression:

| cohort | LR AUC | LR Brier | LR coverage |
|---|---|---|---|
| UCI Hungarian | 0.8697 | 0.1537 | 0.9082 |
| UCI Switzerland | 0.7457 | 0.216 | 0.8211 |
| UCI VA Long Beach | 0.7092 | 0.2137 | 0.79 |


Covariate shift (standardised mean difference vs. development training data):


| cohort | age | thalach | oldpeak | ca | sex | exang | cp | slope |
|---|---|---|---|---|---|---|---|---|
| UCI Hungarian | -0.819 | -0.407 | -0.478 | -0.988 | 0.177 | -0.114 | -0.215 | 0.56 |
| UCI Switzerland | 0.049 | -1.101 | -0.39 | 1.329 | 0.706 | 0.174 | 0.608 | 0.301 |
| UCI VA Long Beach | 0.522 | -1.146 | 0.196 | -0.988 | 0.908 | 0.601 | 0.356 | 0.804 |


**Named driver of generalisation failure (largest SHAP attribution shift):** `Number of major vessels (fluoroscopy)` (mean |shift| in attribution share 0.0168).


| feature | UCI Cleveland holdout | UCI Hungarian (frozen) | UCI Switzerland (frozen) | UCI VA Long Beach (frozen) | rank_UCI Cleveland holdout | shift_UCI Hungarian (frozen) | rank_UCI Hungarian (frozen) | shift_UCI Switzerland (frozen) | rank_UCI Switzerland (frozen) | shift_UCI VA Long Beach (frozen) | rank_UCI VA Long Beach (frozen) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Chest pain type = 4.0 | 0.2779 | 0.2768 | 0.2651 | 0.2819 | 1 | -0.0011 | 1 | -0.0128 | 1 | 0.0039 | 1 |
| Number of major vessels (fluoroscopy) | 0.188 | 0.1606 | 0.1785 | 0.1744 | 2 | -0.0274 | 2 | -0.0095 | 2 | -0.0136 | 2 |
| Male sex | 0.1439 | 0.1553 | 0.1379 | 0.1342 | 3 | 0.0113 | 3 | -0.006 | 3 | -0.0098 | 3 |
| Age | 0.1005 | 0.1001 | 0.0928 | 0.0954 | 4 | -0.0004 | 4 | -0.0077 | 4 | -0.0051 | 4 |
| ST segment slope = 1.0 | 0.0722 | 0.0727 | 0.0801 | 0.077 | 5 | 0.0005 | 5 | 0.0078 | 5 | 0.0048 | 5 |
| Exercise-induced angina | 0.053 | 0.0583 | 0.0656 | 0.0672 | 6 | 0.0054 | 7 | 0.0126 | 6 | 0.0143 | 6 |
| Maximum heart rate achieved | 0.0507 | 0.0688 | 0.0605 | 0.0543 | 7 | 0.0181 | 6 | 0.0097 | 7 | 0.0035 | 7 |
| ST depression (exercise) | 0.0469 | 0.0444 | 0.0579 | 0.0484 | 8 | -0.0025 | 8 | 0.011 | 8 | 0.0015 | 8 |
| ST segment slope = 2.0 | 0.0342 | 0.0337 | 0.0335 | 0.0345 | 9 | -0.0005 | 9 | -0.0007 | 9 | 0.0003 | 9 |
| Chest pain type = 3.0 | 0.0325 | 0.0291 | 0.0281 | 0.0327 | 10 | -0.0034 | 10 | -0.0044 | 10 | 0.0001 | 10 |
| Chest pain type = 1.0 | 0 | 0 | 0 | 0 | 12 | 0 | 12 | 0 | 12 | 0 | 12 |
| Chest pain type = 2.0 | 0 | 0 | 0 | 0 | 12 | 0 | 12 | 0 | 12 | 0 | 12 |
| ST segment slope = 3.0 | 0 | 0 | 0 | 0 | 12 | 0 | 12 | 0 | 12 | 0 | 12 |

![cross-dataset SHAP](../runs/20261127-201114_seed42/figures/cleveland_8feature__shap_cross_dataset.png)


![cross-dataset reliability](../runs/20261127-201114_seed42/figures/cleveland_8feature__reliability_cross_dataset.png)


![cross-dataset ROC](../runs/20261127-201114_seed42/figures/cleveland_8feature__roc_cross_dataset.png)



_Runtime: 65.5 s_
