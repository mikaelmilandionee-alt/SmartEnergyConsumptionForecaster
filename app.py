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


import html
import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
CSV_PATH = None

FEATURE_COLS = [
    "home_size_sqft",
    "active_appliances",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "kwh_lag_1h",
    "kwh_lag_3h",
    "kwh_lag_24h",
    "kwh_rolling_mean_6h",
]
TARGET_COL = "kwh"

ZONE_PROFILES = {
    "Main Building Floor 1": {"mult": 1.00, "pf": 0.92},
    "Device 2 Manufacturing": {"mult": 1.35, "pf": 0.88},
    "Device 3 Office Block": {"mult": 0.78, "pf": 0.94},
}

PERIOD_HOURS = {
    "Today": 24.0,
    "This Week": 168.0,
    "This Month": 720.0,
}


def load_energy_dataset(csv_path=None):
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp", "kwh"]).sort_values("timestamp").reset_index(drop=True)
        if "home_size_sqft" not in df.columns:
            df["home_size_sqft"] = 1500.0
        if "active_appliances" not in df.columns:
            df["active_appliances"] = 3
        df["home_size_sqft"] = pd.to_numeric(df["home_size_sqft"], errors="coerce").fillna(1500.0)
        df["active_appliances"] = pd.to_numeric(df["active_appliances"], errors="coerce").fillna(3)
        df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")
        return df[["timestamp", "home_size_sqft", "active_appliances", "kwh"]].dropna().reset_index(drop=True)

    timestamps = pd.date_range(start="2026-09-01 00:00:00", periods=24 * 60, freq="h")
    n = len(timestamps)
    hour = timestamps.hour
    is_weekend = (timestamps.dayofweek >= 5).astype(int)
    home_size_sqft = np.full(n, 1500.0)

    base_appliances = (
        1
        + ((hour >= 7) & (hour <= 9)).astype(int) * 2
        + ((hour >= 18) & (hour <= 22)).astype(int) * 3
        + is_weekend * 1
    )
    active_appliances = np.clip(
        base_appliances + np.random.choice([-1, 0, 1], size=n, p=[0.2, 0.6, 0.2]),
        1,
        10,
    )

    daily_wave = 0.45 + 0.35 * np.sin((hour - 6) * np.pi / 12) ** 2
    evening_boost = np.where((hour >= 18) & (hour <= 22), 0.55, 0.0)
    size_factor = (home_size_sqft / 1000.0) * 0.25
    appliance_factor = active_appliances * 0.22
    noise = np.random.normal(0, 0.12, size=n)

    kwh = np.clip(size_factor + appliance_factor + daily_wave + evening_boost + noise, 0.15, None)

    return pd.DataFrame({
        "timestamp": timestamps,
        "home_size_sqft": home_size_sqft,
        "active_appliances": active_appliances,
        "kwh": np.round(kwh, 3),
    })


def build_lag_features(df):
    data = df.copy()
    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["is_peak_hour"] = ((data["hour"] >= 18) & (data["hour"] <= 22)).astype(int)
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

    data["kwh_lag_1h"] = data["kwh"].shift(1)
    data["kwh_lag_3h"] = data["kwh"].shift(3)
    data["kwh_lag_24h"] = data["kwh"].shift(24)
    data["kwh_rolling_mean_6h"] = data["kwh"].shift(1).rolling(window=6).mean()
    return data.dropna().reset_index(drop=True)


raw_df = load_energy_dataset(CSV_PATH)
feature_df = build_lag_features(raw_df)
recent_kwh_series = [float(v) for v in raw_df["kwh"].tail(24)]

X = feature_df[FEATURE_COLS]
y = feature_df[TARGET_COL]
split_idx = int(len(feature_df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

models = {
    "Ridge Regression (Baseline)": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ]),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=150, max_depth=10, random_state=42, n_jobs=-1
    ),
    "MLP Regressor": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=500,
            random_state=42,
        )),
    ]),
}

evaluation_records = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    evaluation_records.append({
        "Model": name,
        "MAE": round(float(mean_absolute_error(y_test, preds)), 4),
        "RMSE": round(float(root_mean_squared_error(y_test, preds)), 4),
        "R2": round(float(r2_score(y_test, preds)), 4),
    })

tscv = TimeSeriesSplit(n_splits=4)
rf_search = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid={"n_estimators": [100, 200], "max_depth": [8, 12, None]},
    cv=tscv,
    scoring="neg_mean_absolute_error",
)
rf_search.fit(X_train, y_train)
best_rf = rf_search.best_estimator_
best_rf_preds = best_rf.predict(X_test)

evaluation_records.append({
    "Model": f"Tuned Random Forest {rf_search.best_params_}",
    "MAE": round(float(mean_absolute_error(y_test, best_rf_preds)), 4),
    "RMSE": round(float(root_mean_squared_error(y_test, best_rf_preds)), 4),
    "R2": round(float(r2_score(y_test, best_rf_preds)), 4),
})

metrics_df = pd.DataFrame(evaluation_records).sort_values("MAE").reset_index(drop=True)
best_model_name = str(metrics_df.loc[0, "Model"])
best_model = best_rf if "Tuned Random Forest" in best_model_name else models[best_model_name]


def safe_float(value, default):
    try:
        if value is None or str(value).strip() == "":
            return float(default)
        num = float(value)
        return float(default) if (np.isnan(num) or np.isinf(num)) else num
    except (TypeError, ValueError):
        return float(default)


def safe_int(value, default, low=None, high=None):
    num = int(round(safe_float(value, default)))
    if low is not None:
        num = max(low, num)
    if high is not None:
        num = min(high, num)
    return num


def predict_hourly_kwh(home_size_sqft, active_appliances, hour_val, day_of_week):
    is_weekend = 1 if day_of_week >= 5 else 0
    is_peak = 1 if 18 <= hour_val <= 22 else 0
    lag_1h = float(recent_kwh_series[-1])
    lag_3h = float(np.mean(recent_kwh_series[-3:]))
    lag_24h = float(recent_kwh_series[0])
    rolling_6h = float(np.mean(recent_kwh_series[-6:]))

    x_input = pd.DataFrame([{
        "home_size_sqft": float(home_size_sqft),
        "active_appliances": int(active_appliances),
        "hour": int(hour_val),
        "day_of_week": int(day_of_week),
        "is_weekend": is_weekend,
        "is_peak_hour": is_peak,
        "hour_sin": float(np.sin(2 * np.pi * hour_val / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * hour_val / 24.0)),
        "kwh_lag_1h": lag_1h,
        "kwh_lag_3h": lag_3h,
        "kwh_lag_24h": lag_24h,
        "kwh_rolling_mean_6h": rolling_6h,
    }])[FEATURE_COLS]

    pred = float(best_model.predict(x_input)[0])
    return max(0.05, pred)


def make_donut_chart(projected_kwh, size_val, appliances_int, zone_mult):
    base_total = 15417.0
    scale = max(0.30, min(3.0, projected_kwh / base_total))
    v_main = round(4409 * scale * (size_val / 1500.0))
    v_mfg = round(4987 * scale * (appliances_int / 4.0))
    v_off = round(1898 * scale * zone_mult)
    v_hvac = round(2100 * scale)
    v_light = round(1200 * scale)
    v_equip = round(823 * scale)
    total_kwh = v_main + v_mfg + v_off + v_hvac + v_light + v_equip

    labels = [
        "Device 1 Main Building",
        "Device 2 Manufacturing",
        "Device 3 Office Block",
        "HVAC Systems",
        "Lighting",
        "Equipment",
    ]
    values = [v_main, v_mfg, v_off, v_hvac, v_light, v_equip]
    colors = ["#15803d", "#16a34a", "#22c55e", "#4ade80", "#86efac", "#bbf7d0"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.65,
                marker=dict(colors=colors, line=dict(color="#ffffff", width=1.5)),
                textinfo="none",
                hovertemplate="%{label}: %{value:,} kWh (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5, font=dict(size=10, color="#1e293b")),
        annotations=[
            dict(
                text=f"<b>{total_kwh:,}</b><br><span style='font-size:10px;color:#475569'>Total kWh</span>",
                x=0.5,
                y=0.5,
                font=dict(size=16, color="#0f172a"),
                showarrow=False,
            )
        ],
        margin=dict(t=12, b=58, l=12, r=12),
        height=275,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )

    zone_df = pd.DataFrame([
        {"Zone / Device": "Device 1 Main Building", "Energy (kWh)": f"{v_main:,}"},
        {"Zone / Device": "Device 2 Manufacturing", "Energy (kWh)": f"{v_mfg:,}"},
        {"Zone / Device": "Device 3 Office Block", "Energy (kWh)": f"{v_off:,}"},
    ])
    return fig, zone_df


def make_demand_chart(forecast_kw, appliances_int, hour_val, zone_mult):
    hours_labels = ["00:00", "02:00", "04:00", "06:00", "08:00", "10:00", "12:00", "14:00", "16:00", "18:00", "20:00", "22:00"]
    base_profile = np.array([910, 750, 550, 920, 1150, 1050, 1220, 1280, 1210, 1350, 1250, 980], dtype=float)
    actual_profile = np.round(base_profile * (0.78 + 0.10 * appliances_int) * zone_mult, 1)

    slot_idx = min(len(hours_labels) - 1, max(0, hour_val // 2))
    actual_profile[slot_idx] = round(max(100.0, forecast_kw * 25.0), 1)

    max_threshold = max(1350.0, round(float(np.max(actual_profile)) * 1.12, 1))
    max_profile = np.full(len(hours_labels), max_threshold)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours_labels,
            y=max_profile,
            mode="lines",
            name="Max Demand Threshold",
            line=dict(color="#dc2626", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours_labels,
            y=actual_profile,
            mode="lines+markers",
            name="Actual / Forecast Demand",
            line=dict(color="#2563eb", width=3, shape="spline"),
            marker=dict(size=6, color="#1d4ed8"),
        )
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=10, color="#1e293b")),
        margin=dict(t=12, b=52, l=44, r=16),
        height=245,
        yaxis=dict(range=[0, max_threshold * 1.15], gridcolor="#e2e8f0", tickfont=dict(size=10, color="#1e293b")),
        xaxis=dict(gridcolor="#f1f5f9", tickfont=dict(size=10, color="#1e293b"), tickangle=0),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )

    avg_kw = float(np.mean(actual_profile))
    peak_kw = float(np.max(actual_profile))
    low_kw = float(np.min(actual_profile))
    peak_idx = int(np.argmax(actual_profile))
    low_idx = int(np.argmin(actual_profile))
    variance_kw = peak_kw - low_kw
    variance_pct = (variance_kw / peak_kw * 100.0) if peak_kw > 0 else 0.0
    efficiency_pct = min(99.0, max(50.0, (avg_kw / max_threshold) * 100.0))

    demand_summary_df = pd.DataFrame([
        {"Metric": "Average Demand", "Value": f"{avg_kw:,.0f} kW"},
        {"Metric": "Peak Time & Load", "Value": f"{hours_labels[peak_idx]} ({peak_kw:,.0f} kW)"},
        {"Metric": "Low Demand Time & Load", "Value": f"{hours_labels[low_idx]} ({low_kw:,.0f} kW)"},
        {"Metric": "Demand Variance", "Value": f"{variance_kw:,.0f} kW ({variance_pct:.1f}%)"},
        {"Metric": "Load Efficiency", "Value": f"{efficiency_pct:.0f}%"},
    ])
    return fig, demand_summary_df


def build_advisory_df(hourly_kwh, est_cost, rate_val, hour_val, appliances_int, size_val):
    is_peak = 18 <= hour_val <= 22
    window_text = "Peak Window (18:00-22:00)" if is_peak else "Standard / Off-Peak Window"
    est_savings = est_cost * 0.18 if is_peak else est_cost * 0.06

    return pd.DataFrame([
        {
            "Category": "Tariff & Cost Outlook",
            "Guidance": f"{window_text} at PHP {rate_val:.2f}/kWh -> Estimated cost: PHP {est_cost:,.2f}",
        },
        {
            "Category": "Load Shifting",
            "Guidance": (
                "Shift high-draw appliances (laundry, water heater, dryer) outside 18:00-22:00 to reduce peak demand."
                if is_peak
                else "Current hour is outside evening peak; suitable for scheduled heavy appliance runs."
            ),
        },
        {
            "Category": "Appliance Coordination",
            "Guidance": (
                f"{appliances_int} active appliances selected: stagger heavy equipment startups to avoid simultaneous load spikes."
                if appliances_int >= 4
                else f"{appliances_int} active appliances selected: keep loads balanced and power down idle devices."
            ),
        },
        {
            "Category": "Space & HVAC Efficiency",
            "Guidance": (
                f"Area {size_val:,.0f} sq. ft.: isolate unused rooms and optimize HVAC setpoints."
                if size_val >= 1800
                else f"Area {size_val:,.0f} sq. ft.: minimize standby power and check ventilation seals."
            ),
        },
        {
            "Category": "Potential Savings",
            "Guidance": f"Estimated ~PHP {est_savings:,.2f} savings possible through peak-avoidance scheduling.",
        },
    ])


ETHICS_DF = pd.DataFrame([
    {
        "Ethical Risk": "Daily Routine & Occupancy Privacy",
        "Impact": "Hourly or sub-hourly energy logs can reveal when residents are home, asleep, or away.",
        "Mitigation": "Use aggregated time intervals, avoid room-level profiling, and keep raw logs local.",
    },
    {
        "Ethical Risk": "Utility Surveillance & Consent",
        "Impact": "Continuous telemetry collection may expose household habits without explicit user awareness.",
        "Mitigation": "Collect only required features, state data purpose clearly, and provide opt-in controls.",
    },
    {
        "Ethical Risk": "Forecast Uncertainty in Budgeting",
        "Impact": "Sudden weather changes or unexpected appliance use can shift actual bills away from point estimates.",
        "Mitigation": "Treat predictions and cost estimates as planning support rather than guaranteed utility charges.",
    },
])


def update_app(
    user_name,
    selected_zone,
    display_mode,
    time_period,
    home_size_sqft,
    active_appliances,
    hour_val,
    day_of_week,
    rate_per_kwh,
):
    clean_name = str(user_name).strip() if user_name and str(user_name).strip() else "Guest"
    safe_name = html.escape(clean_name)
    zone_name = str(selected_zone) if selected_zone in ZONE_PROFILES else "Main Building Floor 1"
    mode_name = str(display_mode) if display_mode else "Real-Time"
    period_name = str(time_period) if time_period in PERIOD_HOURS else "Today"

    size_val = max(100.0, safe_float(home_size_sqft, 1500.0))
    appliances_int = safe_int(active_appliances, 4, 1, 10)
    hour_int = safe_int(hour_val, 18, 0, 23)
    dow_int = safe_int(day_of_week, 3, 0, 6)
    rate_val = max(0.0, safe_float(rate_per_kwh, 11.50))

    hourly_kwh = predict_hourly_kwh(size_val, appliances_int, hour_int, dow_int)
    zone_info = ZONE_PROFILES[zone_name]
    zone_mult = zone_info["mult"]
    pf_val = zone_info["pf"]
    hours_count = PERIOD_HOURS[period_name]

    forecast_kw = hourly_kwh * zone_mult
    apparent_kva = forecast_kw / pf_val
    projected_kwh = hourly_kwh * hours_count * zone_mult
    est_cost = projected_kwh * rate_val

    header_md = (
        f"## Hello, {safe_name}\n"
        f"**Zone:** {html.escape(zone_name)} | **Mode:** {html.escape(mode_name)} | "
        f"**Horizon:** {html.escape(period_name)} | **Hour:** {hour_int:02d}:00 | "
        f"**Model:** {html.escape(best_model_name.split(' {')[0])}"
    )

    kpi_md = (
        "| Apparent Power (kVA) | Projected Energy (kWh) | Forecast Load (kW) | Estimated Cost (PHP) |\n"
        "| :---: | :---: | :---: | :---: |\n"
        f"| **{apparent_kva:,.2f} kVA** (PF {pf_val:.2f}) | **{projected_kwh:,.1f} kWh** | "
        f"**{forecast_kw:,.2f} kW** ({hour_int:02d}:00) | **PHP {est_cost:,.2f}** (@ {rate_val:.2f}/kWh) |"
    )

    donut_fig, zone_df = make_donut_chart(projected_kwh, size_val, appliances_int, zone_mult)
    line_fig, demand_df = make_demand_chart(forecast_kw, appliances_int, hour_int, zone_mult)
    advisory_df = build_advisory_df(hourly_kwh, est_cost, rate_val, hour_int, appliances_int, size_val)

    return (
        header_md,
        kpi_md,
        donut_fig,
        zone_df,
        line_fig,
        demand_df,
        advisory_df,
        metrics_df,
        ETHICS_DF,
    )


with gr.Blocks(title="Smart Energy Consumption Forecaster (Topic 18)") as demo:
    header_display = gr.Markdown()

    with gr.Row():
        user_name_input = gr.Textbox(label="Your Name", value="Mary", placeholder="Enter your name")
        zone_input = gr.Dropdown(
            label="Select Device / Zone",
            choices=["Main Building Floor 1", "Device 2 Manufacturing", "Device 3 Office Block"],
            value="Main Building Floor 1",
        )
        mode_input = gr.Dropdown(label="Display Mode", choices=["Real-Time", "Hourly", "Daily"], value="Real-Time")
        period_input = gr.Dropdown(label="Time Period", choices=["Today", "This Week", "This Month"], value="Today")

    with gr.Row():
        size_input = gr.Number(label="Home / Facility Size (sq. ft.)", value=1500, minimum=100, maximum=50000)
        appliances_input = gr.Slider(label="Active Appliances", minimum=1, maximum=10, step=1, value=4)
        hour_input = gr.Slider(label="Hour of Day (0-23)", minimum=0, maximum=23, step=1, value=18)
        day_input = gr.Dropdown(
            label="Day of Week",
            choices=[
                ("Monday", 0),
                ("Tuesday", 1),
                ("Wednesday", 2),
                ("Thursday", 3),
                ("Friday", 4),
                ("Saturday", 5),
                ("Sunday", 6),
            ],
            value=3,
        )
        rate_input = gr.Number(label="Electricity Rate (PHP per kWh)", value=11.50, minimum=0.0, maximum=100.0)

    apply_button = gr.Button("Apply Filter", variant="primary")
    kpi_display = gr.Markdown()

    with gr.Tabs():
        with gr.Tab("Overview & Demand"):
            with gr.Row():
                with gr.Column(scale=6):
                    gr.Markdown("### Energy Consumption Overview")
                    donut_plot = gr.Plot(show_label=False)
                    zone_table = gr.Dataframe(interactive=False, wrap=True)
                with gr.Column(scale=6):
                    gr.Markdown("### Max vs Actual Demand")
                    demand_plot = gr.Plot(show_label=False)
                    demand_table = gr.Dataframe(interactive=False, wrap=True)

        with gr.Tab("Cost & Load Advisory"):
            gr.Markdown("### Practical Cost & Load-Shifting Recommendations")
            advisory_table = gr.Dataframe(interactive=False, wrap=True)

        with gr.Tab("Model Evaluation"):
            gr.Markdown("### Regression Model Comparison (Chronological Test Set)")
            metrics_table = gr.Dataframe(interactive=False, wrap=True)

        with gr.Tab("Ethics & Privacy"):
            gr.Markdown("### Ethical Risk, Privacy & Mitigation Summary")
            ethics_table = gr.Dataframe(interactive=False, wrap=True)

    all_inputs = [
        user_name_input,
        zone_input,
        mode_input,
        period_input,
        size_input,
        appliances_input,
        hour_input,
        day_input,
        rate_input,
    ]
    all_outputs = [
        header_display,
        kpi_display,
        donut_plot,
        zone_table,
        demand_plot,
        demand_table,
        advisory_table,
        metrics_table,
        ethics_table,
    ]

    apply_button.click(fn=update_app, inputs=all_inputs, outputs=all_outputs)
    user_name_input.submit(fn=update_app, inputs=all_inputs, outputs=all_outputs)
    demo.load(fn=update_app, inputs=all_inputs, outputs=all_outputs)

if __name__ == "__main__":
    demo.launch(share=True)

