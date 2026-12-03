# Smart Energy Consumption Forecaster

An end-to-end machine learning forecasting application built for **Fundamentals of Artificial Intelligence (FUNDAI)** under **Topic #18: Smart Energy Consumption Forecaster**. It uses tabular regression with lag features (`lag_1h_kwh`, `lag_24h_kwh`), household/appliance attributes, and time-of-day context to predict hourly electricity usage (`kWh`), estimated cost in PHP (`₱11.50/kWh`), carbon footprint (`kg CO₂`), cost-saving tips, and privacy/surveillance risk notes through an interactive Gradio interface.

## Repository Structure
- `SmartEnergyConsumptionForecaster.ipynb`: Master Google Colab notebook (synthetic/tabular dataset setup, lag feature pipeline, baseline & ensemble training/evaluation, and Gradio launch)
- `app.py`: Standalone Gradio application script (`gr.Blocks` interface styled with a blue sidebar and clean cards)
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
- ROMERO, MARY ERLIANCHE B.: Data pipeline, lag feature formulation, dataset notes, and ethics/privacy analysis
- MILAN, MIKAEL DIONEE : Tabular regression models, hyperparameter tuning, and metric evaluation (MAE, RMSE, R²)
- SANTILLAN, FAITH ANGELA U.: Gradio interface (app.py), cost-saving advisories, visual assets, and Appendix D PDF report
