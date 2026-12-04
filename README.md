# Smart Energy Consumption Forecaster

An end-to-end machine learning forecasting application built for **Fundamentals of Artificial Intelligence (FUNDAI)** under **Topic #18: Smart Energy Consumption Forecaster**. It uses tabular regression with lag, rolling, and cyclical time features (`kwh_lag_1h`, `kwh_lag_3h`, `kwh_lag_24h`, `kwh_rolling_mean_6h`, `hour_sin`, `hour_cos`), facility/appliance inputs, and a chronological train-test split to forecast electricity usage (`kWh`), estimated cost in PHP (`PHP 11.50/kWh` default), apparent power (`kVA`) and forecast load (`kW`), cost-saving and load-shifting advisories, and privacy/surveillance risk notes through an interactive Gradio interface.

## Repository Structure
- `SmartEnergyConsumptionForecaster.ipynb`: Master Google Colab notebook (60-day hourly dataset setup, lag/rolling/cyclical feature engineering, chronological split, model training/tuning with `TimeSeriesSplit`, evaluation, and Gradio launch)
- `app.py`: Standalone Gradio application script (`gr.Blocks` interface with `Overview & Demand`, `Cost & Load Advisory`, `Model Evaluation`, and `Ethics & Privacy` tabs and Plotly charts)
- `requirements.txt`: Required Python packages
- `data/`: Dataset notes, schema documentation, and reproducible sample/generator notes
- `docs/`: Technical report draft/final following Appendix D and M1/M2 project documents
- `assets/`: Architecture diagram, evaluation plots, and Gradio UI screenshots

## How to Run
### Option A: Google Colab (Master Workflow)
1. Open `SmartEnergyConsumptionForecaster.ipynb` in Google Colab.
2. Click **Runtime → Restart and run all** to run every cell end-to-end without errors.
3. Use the generated Gradio link (inline or public `share=True` URL) to test live inputs.

### Option B: Local / Script Execution (`app.py`)
```bash
pip install -r requirements.txt
python app.py
```

## Team & Roles
- **ROMERO, MARY ERLIANCHE B.:** Data pipeline, lag/rolling/cyclical feature formulation, dataset notes (`data/README.md`), and ethics/privacy analysis.
- **MILAN, MIKAEL DIONEE A.:** Tabular regression models, `TimeSeriesSplit` hyperparameter tuning, and metric evaluation (`MAE`, `RMSE`, `R²`).
- **SANTILLAN, FAITH ANGELA U.:** Gradio interface (`app.py`), dependencies (`requirements.txt`), cost-saving advisories, visual assets (`assets/`), and Appendix D PDF report.
