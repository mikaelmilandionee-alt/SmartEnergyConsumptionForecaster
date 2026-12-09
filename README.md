# Smart Energy Consumption Forecaster

An end-to-end machine learning forecasting and energy management application built for Fundamentals of Artificial Intelligence (**FUNDAI 2026**) under **Topic #18: Smart Energy Consumption Forecaster** (`EMS Control - Energy Management`).

The project synthesizes multi-facility hourly electricity data, builds leak-free per-facility lag, rolling, and cyclical features, evaluates tabular regression models with chronological `TimeSeriesSplit` cross-validation and a chronological hold-out split, and serves forecasts, demand curves, cost/load-shifting advisories, 24-hour CSV audit logs, account settings, and an ethical risk governance matrix through an interactive Gradio interface.

## Team & Roles

- **ROMERO, MARY ERLIANCHE B.:** Dataset synthesis and loading (`data/README.md`), per-facility lag/rolling/cyclical feature engineering, ethical and privacy risk analysis, and UI/workflow integration.
- **MILAN, MIKAEL DIONEE A.:** Tabular regression candidates (`Ridge`, `RandomForestRegressor`, `MLPRegressor`), `GridSearchCV` with `TimeSeriesSplit`, cross-validation and hold-out evaluation (`MAE`, `RMSE`, `R2`), and permutation feature importance.
- **SANTILLAN, FAITH ANGELA U.:** Gradio interface (`EMS Control`), operational thresholds and advisories, audit log export, dependencies (`requirements.txt`), and technical report draft (`docs/TECHNICAL_REPORT_DRAFT.md`).

## Repository Structure

- `SmartEnergyConsumptionForecaster.ipynb`: Master 10-cell Google Colab notebook covering dataset loading/synthesis, per-facility feature engineering, chronological train/test split, `TimeSeriesSplit` model selection, and the full 6-module `EMS Control` Gradio app.
- `app.py`: Standalone Python Gradio script aligned with the notebook's multi-facility forecasting, cross-validation selection, and `EMS Control` interface.
- `requirements.txt`: Python dependencies required to run the notebook and standalone script.
- `data/README.md`: Dataset schema, multi-facility synthesis parameters, feature engineering notes, and privacy considerations.
- `data/sample_smart_energy.csv`: Small sample CSV file.
- `docs/TECHNICAL_REPORT_DRAFT.md`: Technical report / Appendix D draft.
- `assets/architecture_diagram.png`: System architecture visual asset.
- `Project_Links.txt`: Repository and demo reference links.

## How to Run

### Option A: Google Colab (Master Workflow)

1. Open `SmartEnergyConsumptionForecaster.ipynb` in Google Colab.
2. Run the cells in order (or select **Runtime -> Run all**) to load/synthesize data, engineer features, run `TimeSeriesSplit` cross-validation, and launch `EMS Control`.
3. Use the displayed Gradio view to test filters, thresholds, reports, account profiles, and the user manual.

### Option B: Local / Script Execution (`app.py`)

```bash
pip install -r requirements.txt
python app.py
```
