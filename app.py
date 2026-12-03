import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import gradio as gr

TARIFF_PHP_PER_KWH = 11.50
CO2_KG_PER_KWH = 0.70
FEATURE_COLS = [
    "home_size_sqft",
    "appliance_count",
    "time_of_day_hour",
    "is_weekend",
    "lag_1h_kwh",
    "lag_24h_kwh",
]


def load_data_and_train():
    np.random.seed(42)
    n_samples = 3000

    home_size_sqft = np.random.randint(350, 2800, n_samples)
    appliance_count = np.random.randint(1, 15, n_samples)
    time_of_day_hour = np.random.randint(0, 24, n_samples)
    is_weekend = np.random.choice([0, 1], size=n_samples, p=[0.71, 0.29])
    lag_1h_kwh = np.round(np.random.uniform(0.1, 5.0, n_samples), 2)
    lag_24h_kwh = np.round(np.random.uniform(0.1, 5.5, n_samples), 2)

    base_load = (
        (home_size_sqft * 0.0011)
        + (appliance_count * 0.38)
        + (lag_1h_kwh * 0.35)
        + (lag_24h_kwh * 0.25)
    )
    peak_multiplier = np.where((time_of_day_hour >= 17) & (time_of_day_hour <= 22), 1.40, 1.0)
    kwh_usage = np.maximum(
        np.round(base_load * peak_multiplier + np.random.normal(0, 0.12, n_samples), 2),
        0.1,
    )

    df = pd.DataFrame({
        "home_size_sqft": home_size_sqft,
        "appliance_count": appliance_count,
        "time_of_day_hour": time_of_day_hour,
        "is_weekend": is_weekend,
        "lag_1h_kwh": lag_1h_kwh,
        "lag_24h_kwh": lag_24h_kwh,
        "kwh_usage": kwh_usage,
    })

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURE_COLS], df["kwh_usage"], test_size=0.2, random_state=42
    )

    models = {
        "Ridge (Baseline)": Ridge(alpha=1.0),
        "Random Forest (Main)": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42
        ),
    }

    eval_rows = []
    for name, est in models.items():
        est.fit(X_train, y_train)
        preds = est.predict(X_test)
        eval_rows.append({
            "Model": name,
            "MAE (kWh)": round(float(mean_absolute_error(y_test, preds)), 4),
            "RMSE (kWh)": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            "R2": round(float(r2_score(y_test, preds)), 4),
        })

    return models["Random Forest (Main)"], pd.DataFrame(eval_rows)


rf_model, metrics_df = load_data_and_train()


def make_forecast_plot(selected_hour, predicted_kwh, lag_24h_kwh):
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"

    hours = np.arange(0, 24)
    baseline = np.maximum(0.2, float(lag_24h_kwh) * (0.85 + 0.25 * np.sin(2 * np.pi * (hours - 6) / 24)))
    forecast = baseline.copy()

    for h in range(24):
        dist = abs(h - int(selected_hour))
        if dist <= 3:
            w = np.exp(-0.5 * (dist ** 2))
            forecast[h] = (1 - w) * forecast[h] + w * float(predicted_kwh)

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.plot(hours, baseline, linestyle="--", color="#DC2626", linewidth=1.5, label="24h Lag Reference")
    ax.plot(hours, forecast, marker="o", markersize=4, color="#1D4ED8", linewidth=2.2, label="Forecasted kWh")
    ax.axvspan(17, 22, color="#FEF3C7", alpha=0.55, label="Peak Window (17:00–22:00)")
    ax.axvline(int(selected_hour), color="#0284C7", linestyle=":", linewidth=1.4)
    ax.set_title("24-Hour Energy Consumption Profile (kWh)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Hour of Day (0–23)", fontsize=9, color="#475569")
    ax.set_ylabel("Usage (kWh)", fontsize=9, color="#475569")
    ax.set_xticks(np.arange(0, 24, 2))
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def predict_energy_and_advise(home_size_sqft, appliance_count, time_of_day_hour, is_weekend, lag_1h_kwh, lag_24h_kwh):
    input_df = pd.DataFrame([[
        float(home_size_sqft),
        int(appliance_count),
        int(time_of_day_hour),
        1 if is_weekend else 0,
        float(lag_1h_kwh),
        float(lag_24h_kwh),
    ]], columns=FEATURE_COLS)

    predicted_kwh = float(rf_model.predict(input_df)[0])
    estimated_cost_php = predicted_kwh * TARIFF_PHP_PER_KWH
    estimated_co2_kg = predicted_kwh * CO2_KG_PER_KWH

    tips = []
    if 17 <= int(time_of_day_hour) <= 22:
        tips.append("**Peak Rate Window (5 PM – 10 PM):** High grid demand detected. Defer heavy electrical loads (washing machines, water heaters, irons) to off-peak hours to reduce grid strain.")
    if int(appliance_count) >= 7:
        tips.append("**High Active Load:** Multiple devices running simultaneously. Audit background electronics for phantom power consumption.")
    if float(lag_1h_kwh) > 3.0:
        tips.append("**Surge Trajectory:** Your previous hour consumption was high. Check HVAC/AC thermostat settings.")
    if not tips:
        tips.append("**Efficient Operations:** Energy usage is aligned with optimal baseline patterns.")

    privacy_note = (
        "**Privacy & Routine Surveillance Note:**\n"
        "Smart meter time-series data at high frequencies can expose household daily routines, including sleep cycles, "
        "occupancy shifts, and prolonged absences. To prevent unwarranted utility surveillance, granular readings should undergo "
        "local differential privacy noise injection or time-window aggregation before external cloud transmission."
    )

    return (
        f"**Predicted Consumption**\n\n# {predicted_kwh:.2f} kWh",
        f"**Estimated Hourly Cost**\n\n# ₱{estimated_cost_php:.2f} / hr",
        f"**Est. Carbon Impact**\n\n# {estimated_co2_kg:.2f} kg CO₂",
        make_forecast_plot(time_of_day_hour, predicted_kwh, lag_24h_kwh),
        "\n\n".join(tips),
        privacy_note,
        metrics_df,
    )


EMS_CSS = """
.gradio-container { background-color: #F1F5F9 !important; font-family: 'Inter', 'Segoe UI', sans-serif; }
#ems-sidebar { background: linear-gradient(180deg, #1D4ED8 0%, #1E3A8A 100%); border-radius: 14px; padding: 18px; }
#ems-sidebar h2, #ems-sidebar h3, #ems-sidebar p, #ems-sidebar label, #ems-sidebar span { color: #FFFFFF !important; }
.ems-card { background: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-radius: 12px !important; padding: 14px !important; }
.kpi-blue { background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%) !important; border-radius: 12px !important; padding: 14px !important; }
.kpi-blue * { color: #FFFFFF !important; }
.kpi-green { background: #ECFDF5 !important; border: 1px solid #86EFAC !important; border-radius: 12px !important; padding: 14px !important; }
"""

with gr.Blocks(css=EMS_CSS, title="Smart Energy Consumption Forecaster") as demo:
    with gr.Row():
        with gr.Column(scale=1, elem_id="ems-sidebar"):
            gr.Markdown("## EMS Control\n*Smart Energy Forecaster*")
            gr.Markdown("### Forecast Inputs")
            in_home_size = gr.Number(label="Home Size (sq ft)", value=850)
            in_appliances = gr.Slider(minimum=1, maximum=15, step=1, label="Active Appliances", value=5)
            in_hour = gr.Slider(minimum=0, maximum=23, step=1, label="Time of Day (Hour 0–23)", value=19)
            in_weekend = gr.Checkbox(label="Weekend Period?", value=False)
            in_lag_1h = gr.Number(label="Lag 1-Hour Usage (kWh)", value=1.80)
            in_lag_24h = gr.Number(label="Lag 24-Hour Usage (kWh)", value=2.10)
            btn_run = gr.Button("Predict Consumption", variant="primary")

        with gr.Column(scale=4):
            gr.Markdown("## Smart Energy Consumption Forecaster\n*Tabular regression predicting smart home kWh usage while auditing routine privacy risks and utility surveillance concerns.*")

            with gr.Row():
                with gr.Column(elem_classes="kpi-blue"):
                    out_kwh = gr.Markdown("**Predicted Consumption**\n\n# --")
                with gr.Column(elem_classes="kpi-blue"):
                    out_cost = gr.Markdown("**Estimated Hourly Cost**\n\n# --")
                with gr.Column(elem_classes="kpi-green"):
                    out_co2 = gr.Markdown("**Est. Carbon Impact**\n\n# --")

            with gr.Tabs():
                with gr.TabItem("Dashboard"):
                    with gr.Row():
                        with gr.Column(scale=2, elem_classes="ems-card"):
                            out_plot = gr.Plot()
                        with gr.Column(scale=1, elem_classes="ems-card"):
                            gr.Markdown("### Actionable Cost-Saving Tips")
                            out_tips = gr.Markdown()
                    with gr.Row():
                        with gr.Column(elem_classes="ems-card"):
                            gr.Markdown("### Ethical & Privacy Analysis")
                            out_privacy = gr.Markdown()

                with gr.TabItem("Model Evaluation"):
                    with gr.Column(elem_classes="ems-card"):
                        gr.Markdown("### Tabular Model Comparison")
                        out_metrics = gr.Dataframe(interactive=False)

    inputs = [in_home_size, in_appliances, in_hour, in_weekend, in_lag_1h, in_lag_24h]
    outputs = [out_kwh, out_cost, out_co2, out_plot, out_tips, out_privacy, out_metrics]

    demo.load(fn=predict_energy_and_advise, inputs=inputs, outputs=outputs)
    btn_run.click(fn=predict_energy_and_advise, inputs=inputs, outputs=outputs)

if __name__ == "__main__":
    demo.launch(share=True)
