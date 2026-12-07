# FUNDAI Final Project Technical Report (Appendix D)
**Topic #18: Smart Energy Consumption Forecaster**

# Appendix D: Technical Project Proposal & Progress Report
**Project Title:** Smart Energy Consumption Forecaster (Topic #18)  
**Course:** FUNDAI 2026  
**Team Members:**  MILAN, MIKAEL DIONEE A. | ROMERO, MARY ERLIANCHE B. | SANTILLAN, FAITH ANGELA U.  

---

## 1. Problem Statement & Objectives
Facility and household electricity consumers often lack visibility into how hourly load patterns, appliance activity, and time-of-use tariffs drive peak demand and energy costs until a billing cycle ends. At the same time, fine-grained smart-meter telemetry raises privacy concerns by potentially revealing occupancy schedules, daily routines, and unauthorized profiling risks.

This project addresses these objectives by:
1. Forecasting hourly electricity consumption (`kwh`) across multiple facility sizes using supervised tabular regression with per-facility lag, rolling, and cyclical features.
2. Translating model forecasts into facility demand (`kW`), apparent power (`kVA`), reactive power (`kVAR`), power factor checks, PHP cost estimates, load-shifting advisories, and downloadable 24-hour CSV audit logs in an interactive Gradio application (`EMS Control - Energy Management`).
3. Embedding privacy awareness, session-scoped data handling, advisory-only load guidance, and an ethical risk governance matrix directly into the workflow.

---

## 2. Dataset & Feature Engineering (ROMERO, MARY ERLIANCHE B.)
The pipeline loads a structured tabular dataset (with optional external CSV support via `CSV_PATH`) and synthesizes 4 multi-size facilities (`1,000.0`, `1,500.0`, `2,200.0`, and `3,200.0` sq. ft.) across `720` hourly timestamps per site starting `2026-09-01 00:00:00`, yielding `2,880` raw records with columns `site_id`, `timestamp`, `home_size_sqft`, `active_appliances`, and `kwh`.

To prevent cross-facility and look-ahead data leakage, lag and rolling statistics are computed strictly per `site_id` using shifted historical values:
- **Calendar & Peak Indicators:** `hour` (`0–23`), `day_of_week` (`0–6`), `is_weekend`, and `is_peak_hour` (`18:00–22:00`).
- **Cyclical Encodings:** `hour_sin` and `hour_cos` over a 24-hour cycle.
- **Per-Facility Lag & Rolling Features:** `kwh_lag_1h`, `kwh_lag_3h`, `kwh_lag_24h`, and `kwh_rolling_mean_6h` (`shift(1).rolling(window=6).mean()`).

After dropping rows with missing lag/rolling values, the dataset is split chronologically by timestamp at 80% (`2,224` training rows and `560` test rows, split at `2026-09-25 04:00:00`).

---

## 3. Modeling, Cross-Validation & Selection (MILAN, MIKAEL DIONEE A.)
Four tabular regression candidates are trained and evaluated on chronological splits:
1. **Ridge Regression (Baseline):** `StandardScaler` + `Ridge(alpha=1.0)`.
2. **MLP Regressor:** `StandardScaler` + `MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", max_iter=800)`.
3. **Random Forest (Tuned):** Hyperparameter grid search (`n_estimators` in `[100, 200]`, `max_depth` in `[8, 12, None]`) using `TimeSeriesSplit(n_splits=4)` optimizing negative MAE (`best_params_: depth=None, trees=200`).
4. **Random Forest Regressor:** `RandomForestRegressor(n_estimators=150, max_depth=10)`.

Model selection is governed by lowest cross-validated `MAE` (`TimeSeriesSplit`) rather than hold-out test selection, and hold-out permutation feature importance is computed for the active production model.

---

## 4. Evaluation Results (MILAN, MIKAEL DIONEE A.)
Across 4-fold chronological `TimeSeriesSplit` cross-validation and the chronological hold-out set:

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test R² | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ridge Regression (Baseline)** | **0.1019** | **0.1290** | **0.9553** | **0.1014** | **0.9581** | **PRODUCTION MODEL** |
| MLP Regressor | 0.1215 | 0.1541 | 0.9345 | 0.1033 | 0.9549 | Candidate |
| Random Forest (Tuned: depth=None, trees=200) | 0.1263 | 0.1617 | 0.9292 | 0.1166 | 0.9436 | Candidate |
| Random Forest Regressor | 0.1265 | 0.1621 | 0.9289 | 0.1155 | 0.9444 | Candidate |

`Ridge Regression (Baseline)` achieved the strongest cross-validation and hold-out performance (`CV MAE = 0.1019`, `CV R² = 0.9553`, `Test MAE = 0.1014`, `Test R² = 0.9581`) and was automatically activated as the production model.

---

## 5. Interactive Dashboard, Operational Controls & Ethics (SANTILLAN, FAITH ANGELA U. & ROMERO, MARY ERLIANCHE B.)
The Gradio web application (`EMS Control - Energy Management`) provides six views:
- **Dashboard:** Displays alert banners, KPI cards (`kVA`, `kWh`, `kVAR`, `PF`, `Estimated Cost`, `Peak Demand`, `Selected-Hour Forecast`, `Potential Savings`), a Plotly consumption breakdown donut chart, and a `Max vs Actual Demand` chart (`Real-Time`, `Hourly`, and `Daily` modes) with demand summary metrics.
- **Analytics:** Displays hold-out permutation feature importance, a 5-block daily `Peak Load Breakdown` chart and table with time-of-use multipliers (`1.20x` peak `18:00–22:00`, `0.85x` off-peak `23:00–05:00`, `1.00x` standard), and rule-based load-shifting and power factor advisories.
- **Configuration:** Allows live adjustment of `Max Demand Cutoff (kW)`, `Safety Buffer Margin (%)`, `Target Power Factor Setpoint`, and `Daily Cost Budget (₱)` (default `₱300,000`).
- **Reports:** Displays cross-validation metrics, interactive fold re-runs (`2` to `8` folds), a 7-day hold-out forecast-vs-actual plot, and 24-hour CSV operational audit log generation.
- **Settings & Profile & User Manual:** Supports switching, editing, creating, and deleting session accounts, documents formulas and troubleshooting steps, and presents an `Ethical AI Risk & Privacy Governance` matrix covering daily routine privacy, utility surveillance, algorithmic control, model transparency, data minimisation and erasure, and fair tariff guidance.
