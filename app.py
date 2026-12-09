import html
import os
import tempfile
import warnings
from datetime import datetime, timedelta

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

CSV_PATH = None
SITE_SIZES = [1000.0, 1500.0, 2200.0, 3200.0]
HOURS_PER_SITE = 24 * 30


def synthesize_site(site_id, size, start, periods, seed):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start=start, periods=periods, freq="h")
    hour = ts.hour.values
    is_weekend = (ts.dayofweek >= 5).astype(int)
    base_appliances = (
        1
        + ((hour >= 7) & (hour <= 9)).astype(int) * 2
        + ((hour >= 18) & (hour <= 22)).astype(int) * 3
        + is_weekend
    )
    appliances = np.clip(
        base_appliances + rng.choice([-1, 0, 1], size=periods, p=[0.2, 0.6, 0.2]),
        1,
        10,
    )
    daily_wave = 0.45 + 0.35 * np.sin((hour - 6) * np.pi / 12) ** 2
    evening_boost = np.where((hour >= 18) & (hour <= 22), 0.55, 0.0)
    size_factor = (size / 1000.0) * 0.45
    appliance_factor = appliances * 0.22
    noise = rng.normal(0, 0.12, size=periods)
    kwh = np.clip(size_factor + appliance_factor + daily_wave + evening_boost + noise, 0.15, None)
    return pd.DataFrame({
        "site_id": site_id,
        "timestamp": ts,
        "home_size_sqft": float(size),
        "active_appliances": appliances.astype(int),
        "kwh": np.round(kwh, 3),
    })


def load_energy_dataset(csv_path=None):
    cols = ["site_id", "timestamp", "home_size_sqft", "active_appliances", "kwh"]
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")
        df = df.dropna(subset=["timestamp", "kwh"])
        if "site_id" not in df.columns:
            df["site_id"] = 0
        if "home_size_sqft" not in df.columns:
            df["home_size_sqft"] = 1500.0
        if "active_appliances" not in df.columns:
            df["active_appliances"] = 3
        df["home_size_sqft"] = pd.to_numeric(df["home_size_sqft"], errors="coerce").fillna(1500.0)
        df["active_appliances"] = pd.to_numeric(df["active_appliances"], errors="coerce").fillna(3).astype(int)
        return df[cols].sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    frames = [
        synthesize_site(i, s, "2026-09-01 00:00:00", HOURS_PER_SITE, seed=42 + i)
        for i, s in enumerate(SITE_SIZES)
    ]
    return pd.concat(frames, ignore_index=True)


def build_lag_features(df):
    data = df.sort_values(["site_id", "timestamp"]).copy()
    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["is_peak_hour"] = ((data["hour"] >= 18) & (data["hour"] <= 22)).astype(int)
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)
    grp = data.groupby("site_id")["kwh"]
    data["kwh_lag_1h"] = grp.shift(1)
    data["kwh_lag_3h"] = grp.shift(3)
    data["kwh_lag_24h"] = grp.shift(24)
    data["kwh_rolling_mean_6h"] = grp.transform(lambda s: s.shift(1).rolling(window=6).mean())
    return data.dropna().sort_values(["timestamp", "site_id"]).reset_index(drop=True)


raw_df = load_energy_dataset(CSV_PATH)
feature_df = build_lag_features(raw_df)

FEATURE_COLS = [
    "home_size_sqft", "active_appliances", "hour", "day_of_week", "is_weekend", "is_peak_hour",
    "hour_sin", "hour_cos", "kwh_lag_1h", "kwh_lag_3h", "kwh_lag_24h", "kwh_rolling_mean_6h",
]
TARGET_COL = "kwh"

cutoff_ts = feature_df["timestamp"].sort_values().iloc[int(len(feature_df) * 0.8)]
train_mask = feature_df["timestamp"] < cutoff_ts
X_train, y_train = feature_df.loc[train_mask, FEATURE_COLS], feature_df.loc[train_mask, TARGET_COL]
X_test, y_test = feature_df.loc[~train_mask, FEATURE_COLS], feature_df.loc[~train_mask, TARGET_COL]
test_timestamps = feature_df.loc[~train_mask, "timestamp"]


def _rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


rf_search = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid={"n_estimators": [100, 200], "max_depth": [8, 12, None]},
    cv=TimeSeriesSplit(n_splits=4),
    scoring="neg_mean_absolute_error",
)
rf_search.fit(X_train, y_train)
TUNED_RF_NAME = f"Random Forest (Tuned: depth={rf_search.best_params_['max_depth']}, trees={rf_search.best_params_['n_estimators']})"

candidate_models = {
    "Ridge Regression (Baseline)": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
    "MLP Regressor": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", max_iter=800, random_state=42)),
    ]),
    TUNED_RF_NAME: RandomForestRegressor(**rf_search.best_params_, random_state=42, n_jobs=-1),
}

fitted_models, HOLDOUT = {}, {}
for _name, _est in candidate_models.items():
    _est.fit(X_train, y_train)
    _p = _est.predict(X_test)
    fitted_models[_name] = _est
    HOLDOUT[_name] = {
        "Test MAE": mean_absolute_error(y_test, _p),
        "Test RMSE": _rmse(y_test, _p),
        "Test R2": r2_score(y_test, _p),
    }

SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
MODEL_STATE = {"best_name": None, "best_model": None, "cv_df": None, "cv_status": "", "importance_df": None}


def activate_best_model(cv_df):
    best_name = str(cv_df.sort_values("CV MAE").iloc[0]["Model"])
    MODEL_STATE["best_name"] = best_name
    MODEL_STATE["best_model"] = fitted_models[best_name]
    perm = permutation_importance(
        MODEL_STATE["best_model"], X_test, y_test, n_repeats=5, random_state=42,
        scoring="neg_mean_absolute_error",
    )
    MODEL_STATE["importance_df"] = (
        pd.DataFrame({"Feature": FEATURE_COLS, "Importance": np.clip(perm.importances_mean, 0, None)})
        .sort_values("Importance", ascending=True).reset_index(drop=True)
    )


def run_cross_validation(n_splits=4):
    n_splits = int(max(2, min(8, round(float(n_splits)))))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for name, est in fitted_models.items():
        cv = cross_validate(est, X_train, y_train, cv=tscv, scoring=SCORING, n_jobs=1)
        rows.append({
            "Model": name,
            "CV MAE": round(float(-cv["test_mae"].mean()), 4),
            "CV MAE Std": round(float(cv["test_mae"].std()), 4),
            "CV RMSE": round(float(-cv["test_rmse"].mean()), 4),
            "CV R2": round(float(cv["test_r2"].mean()), 4),
            "Test MAE": round(HOLDOUT[name]["Test MAE"], 4),
            "Test RMSE": round(HOLDOUT[name]["Test RMSE"], 4),
            "Test R2": round(HOLDOUT[name]["Test R2"], 4),
        })
    df = pd.DataFrame(rows).sort_values("CV MAE").reset_index(drop=True)
    df["Status"] = ["PRODUCTION MODEL" if i == 0 else "Candidate" for i in range(len(df))]
    MODEL_STATE["cv_df"] = df
    activate_best_model(df)
    MODEL_STATE["cv_status"] = (
        f"**Validation:** {n_splits}-fold chronological `TimeSeriesSplit` on {len(X_train):,} training rows | "
        f"**Production model:** {MODEL_STATE['best_name']} | Last run: {datetime.now():%Y-%m-%d %H:%M:%S}"
    )
    return df


run_cross_validation(4)

CURRENCY = "₱"
FACILITY_SCALE_KW = 400.0
ZONE_PROFILES = {
    "Main Building - Floor 1": {"mult": 1.00, "pf": 0.92, "label": "Device 1 - Main Building"},
    "Device 2 - Manufacturing": {"mult": 1.35, "pf": 0.88, "label": "Device 2 - Manufacturing"},
    "Device 3 - Office Block": {"mult": 0.78, "pf": 0.94, "label": "Device 3 - Office Block"},
}
PERIOD_DAYS = {"Today": 1.0, "This Week": 7.0, "This Month": 30.0}
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_SHORT = [d[:3] for d in DAY_NAMES]
DAY_MAP = {d: i for i, d in enumerate(DAY_NAMES)}
DEFAULT_CONFIG = {"peak_cutoff_kw": 1350.0, "safety_margin_pct": 12.0, "target_pf": 0.92, "daily_budget": 300000.0}
SYSTEM_CONFIG = dict(DEFAULT_CONFIG)
LOAD_BLOCKS = {
    "Overnight (00-05)": list(range(0, 6)),
    "Morning Ramp (06-11)": list(range(6, 12)),
    "Afternoon (12-17)": list(range(12, 18)),
    "Evening Peak (18-22)": list(range(18, 23)),
    "Late Night (23)": [23],
}


def _safe_float(value, default):
    try:
        if value is None or str(value).strip() == "":
            return float(default)
        num = float(value)
        return float(default) if (np.isnan(num) or np.isinf(num)) else num
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value, default, low=None, high=None):
    num = int(round(_safe_float(value, default)))
    if low is not None:
        num = max(low, num)
    if high is not None:
        num = min(high, num)
    return num


def parse_day_of_week(val):
    if isinstance(val, (int, float, np.number)):
        return int(val) % 7
    s_val = str(val).strip()
    if s_val in DAY_MAP:
        return DAY_MAP[s_val]
    try:
        return int(float(s_val)) % 7
    except (TypeError, ValueError):
        return 3


def initials_of(name):
    parts = str(name).split()
    return "".join(p[0].upper() for p in parts[:2]) or "U"


def money(x):
    return f"{CURRENCY}{x:,.0f}"


def tariff_multiplier(h):
    if 18 <= h <= 22:
        return 1.20
    if h >= 23 or h < 6:
        return 0.85
    return 1.00


def tariff_window(h):
    return "Peak" if 18 <= h <= 22 else ("Off-Peak" if (h >= 23 or h < 6) else "Standard")


def _build_site_profiles(df):
    tmp = df.assign(hour=df["timestamp"].dt.hour)
    agg = tmp.groupby(["site_id", "hour"]).agg(
        kwh=("kwh", "mean"), app=("active_appliances", "mean"), size=("home_size_sqft", "median")
    ).reset_index()
    profiles = {}
    for sid, g in agg.groupby("site_id"):
        g = g.set_index("hour").reindex(range(24)).interpolate().bfill().ffill()
        profiles[sid] = {"size": float(g["size"].iloc[0]), "kwh": g["kwh"].values, "app": g["app"].values}
    return profiles


SITE_PROFILES = _build_site_profiles(raw_df)


def nearest_profile(size):
    return min(SITE_PROFILES.values(), key=lambda p: abs(p["size"] - size))


def forecast_week_kwh(size_val, appliances_int, hour_int):
    prof = nearest_profile(size_val)
    k, a = prof["kwh"], prof["app"]
    rows = []
    for dow in range(7):
        for h in range(24):
            appl = int(np.clip(round(a[h] - a[hour_int] + appliances_int), 1, 10))
            rows.append({
                "home_size_sqft": float(size_val), "active_appliances": appl, "hour": h, "day_of_week": dow,
                "is_weekend": int(dow >= 5), "is_peak_hour": int(18 <= h <= 22),
                "hour_sin": float(np.sin(2 * np.pi * h / 24.0)), "hour_cos": float(np.cos(2 * np.pi * h / 24.0)),
                "kwh_lag_1h": float(k[(h - 1) % 24]),
                "kwh_lag_3h": float(np.mean([k[(h - i) % 24] for i in (1, 2, 3)])),
                "kwh_lag_24h": float(k[h]),
                "kwh_rolling_mean_6h": float(np.mean([k[(h - i) % 24] for i in range(1, 7)])),
            })
    X_new = pd.DataFrame(rows)[FEATURE_COLS]
    pred = MODEL_STATE["best_model"].predict(X_new)
    return np.maximum(0.05, pred).reshape(7, 24)


ZONE_CHOICES = list(ZONE_PROFILES.keys())
DEPARTMENT_CHOICES = ["Operations", "Energy & Sustainability", "Facilities", "Compliance & Governance", "Engineering", "Finance"]


def _now():
    return f"{datetime.now():%Y-%m-%d %H:%M}"


def _acct(role, dept, zone, rate, size, peak=True, pf=True, cost=True):
    return {
        "role": role, "department": dept, "zone": zone, "rate": float(rate), "size": float(size),
        "alerts": {"peak": peak, "pf": pf, "cost": cost}, "updated": _now(),
    }


USER_ACCOUNTS_DB = {
    "Liam Gallagher": _acct("System Administrator", "Operations", "Main Building - Floor 1", 11.50, 1500),
    "Sarah Chen": _acct("Energy Optimization Specialist", "Energy & Sustainability", "Device 2 - Manufacturing", 12.80, 3200, cost=False),
    "Marcus Vance": _acct("Facility Operations Lead", "Facilities", "Device 3 - Office Block", 10.90, 2100, pf=False),
    "Elena Rostova": _acct("Sustainability & Compliance Director", "Compliance & Governance", "Main Building - Floor 1", 11.20, 1800),
}
ACTIVE_STATE = {"name": next(iter(USER_ACCOUNTS_DB))}


def get_active_identity():
    name = ACTIVE_STATE.get("name")
    if name not in USER_ACCOUNTS_DB:
        name = next(iter(USER_ACCOUNTS_DB))
        ACTIVE_STATE["name"] = name
    return name, USER_ACCOUNTS_DB[name]["role"]


def compute_core(user_name, selected_zone, display_mode, time_period, size, appliances, hour, dow, rate, role):
    names = list(USER_ACCOUNTS_DB.keys())
    clean_name = str(user_name).strip() if user_name and str(user_name).strip() else (names[0] if names else "Operator")
    clean_role = str(role).strip() if role and str(role).strip() else "System Administrator"
    zone_name = str(selected_zone) if selected_zone in ZONE_PROFILES else "Main Building - Floor 1"
    mode = str(display_mode) if display_mode in ("Real-Time", "Hourly", "Daily") else "Real-Time"
    period = str(time_period) if time_period in PERIOD_DAYS else "Today"
    size_val = max(100.0, _safe_float(size, 1500.0))
    appl = _safe_int(appliances, 4, 1, 10)
    hour_int = _safe_int(hour, 18, 0, 23)
    dow_int = parse_day_of_week(dow)
    rate_val = max(0.0, _safe_float(rate, 11.50))

    cfg = dict(SYSTEM_CONFIG)
    zone = ZONE_PROFILES[zone_name]
    acct = USER_ACCOUNTS_DB.get(clean_name)
    alerts = acct["alerts"] if acct else {"peak": True, "pf": True, "cost": True}

    week_kw = forecast_week_kwh(size_val, appl, hour_int) * zone["mult"] * FACILITY_SCALE_KW
    day_kw = week_kw[dow_int]
    tariff_arr = np.array([tariff_multiplier(h) for h in range(24)]) * rate_val
    cost_per_day = week_kw @ tariff_arr
    kwh_per_day = week_kw.sum(axis=1)

    period_kwh = {"Today": kwh_per_day[dow_int], "This Week": kwh_per_day.sum(), "This Month": kwh_per_day.sum() * 30 / 7}[period]
    period_cost = {"Today": cost_per_day[dow_int], "This Week": cost_per_day.sum(), "This Month": cost_per_day.sum() * 30 / 7}[period]

    forecast_kw = float(day_kw[hour_int])
    pf = zone["pf"]
    kva = forecast_kw / pf
    kvar = kva * np.sin(np.arccos(pf))
    kvar_target = (forecast_kw / cfg["target_pf"]) * np.sin(np.arccos(cfg["target_pf"]))
    prev_kva = float(day_kw[(hour_int - 1) % 24]) / pf

    safe_limit = cfg["peak_cutoff_kw"] * (1 - cfg["safety_margin_pct"] / 100.0)
    peak_kw = float(day_kw.max())
    peak_window_kwh = float(day_kw[18:23].sum())
    shift_kwh = 0.20 * peak_window_kwh
    shift_savings = shift_kwh * rate_val * (1.20 - 0.85)

    if forecast_kw > cfg["peak_cutoff_kw"]:
        load_status = "critical"
    elif forecast_kw > safe_limit:
        load_status = "warning"
    else:
        load_status = "normal"

    return {
        "name": clean_name, "role": clean_role, "zone_name": zone_name, "zone": zone, "mode": mode, "period": period,
        "size": size_val, "appl": appl, "hour": hour_int, "dow": dow_int, "rate": rate_val, "cfg": cfg, "alerts": alerts,
        "week_kw": week_kw, "day_kw": day_kw, "tariff_arr": tariff_arr, "kwh_per_day": kwh_per_day,
        "cost_per_day": cost_per_day, "period_kwh": float(period_kwh), "period_cost": float(period_cost),
        "forecast_kw": forecast_kw, "pf": pf, "kva": kva, "kvar": kvar, "kvar_target": kvar_target,
        "kva_delta_pct": (kva / prev_kva - 1) * 100 if prev_kva > 0 else 0.0,
        "kwh_delta_pct": (kwh_per_day[dow_int] / (kwh_per_day.sum() / 7) - 1) * 100,
        "kvar_delta_pct": (kvar / kvar_target - 1) * 100 if kvar_target > 0 else 0.0,
        "safe_limit": safe_limit, "peak_kw": peak_kw, "util_pct": peak_kw / cfg["peak_cutoff_kw"] * 100,
        "load_status": load_status, "peak_window_kwh": peak_window_kwh, "shift_kwh": shift_kwh,
        "shift_savings": shift_savings, "day_cost": float(cost_per_day[dow_int]), "day_kwh": float(kwh_per_day[dow_int]),
    }


def tidy_df(df):
    out = df.copy().reset_index(drop=True)
    out.columns = [" ".join(str(col).split()) for col in out.columns]
    return out.fillna("").astype(str)


DONUT_BASE_SHARES = {
    "Device 1 - Main Building": 0.29, "Device 2 - Manufacturing": 0.32, "Device 3 - Office Block": 0.12,
    "HVAC Systems": 0.14, "Lighting": 0.08, "Equipment": 0.05,
}
GREEN_PALETTE = ["#15803d", "#16a34a", "#22c55e", "#4ade80", "#86efac", "#bbf7d0"]
FEATURE_LABEL_MAP = {
    "active_appliances": "Active Appliances",
    "kwh_rolling_mean_6h": "6-Hour Rolling Average",
    "is_peak_hour": "Peak Hour Flag",
    "home_size_sqft": "Facility Footprint (sq ft)",
    "hour_cos": "Cyclical Hour (Cosine)",
    "hour_sin": "Cyclical Hour (Sine)",
    "is_weekend": "Weekend Indicator",
    "kwh_lag_24h": "Lagged Load (24h)",
    "kwh_lag_3h": "Lagged Load (3h)",
    "kwh_lag_1h": "Lagged Load (1h)",
    "day_of_week": "Day of Week",
    "hour": "Hour of Day",
}


def humanize_feature(name):
    return FEATURE_LABEL_MAP.get(name, str(name).replace("_", " ").title())


def make_donut_chart(c):
    shares = dict(DONUT_BASE_SHARES)
    shares[c["zone"]["label"]] *= 1.25
    norm = sum(shares.values())
    labels = list(shares.keys())
    values = [int(round(c["period_kwh"] * shares[l] / norm)) for l in labels]
    total = sum(values)
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, hole=0.65, sort=False,
        marker=dict(colors=GREEN_PALETTE, line=dict(color="#ffffff", width=1.5)), textinfo="none",
        hovertemplate="%{label}: %{value:,} kWh (%{percent})<extra></extra>",
    )])
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5, font=dict(size=10, color="#0f172a")),
        annotations=[dict(
            text=f"<b>{total:,}</b><br><span style='font-size:10px;color:#475569;'>Total kWh consumption</span>",
            x=0.5, y=0.5, font=dict(size=16, color="#0f172a"), showarrow=False)],
        margin=dict(t=12, b=58, l=12, r=12), height=275, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    )
    avg_rate = c["period_cost"] / c["period_kwh"] if c["period_kwh"] > 0 else 0
    table = tidy_df(pd.DataFrame({
        "Device Status": labels[:3],
        "Allocated Energy": [f"{v:,} kWh" for v in values[:3]],
        "Share": [f"{v / total * 100:.1f}%" for v in values[:3]],
        "Est. Cost": [money(v * avg_rate) for v in values[:3]],
    }))
    title = f"### Energy Consumption Overview\n*Distribution of energy consumption across all live devices for {c['period'].lower()} ({DAY_NAMES[c['dow']]} reference)*"
    return fig, table, title


def make_demand_chart(c):
    mode, cutoff, safe = c["mode"], c["cfg"]["peak_cutoff_kw"], c["safe_limit"]
    hours = [f"{h:02d}:00" for h in range(24)]
    fig = go.Figure()
    if mode == "Daily":
        peaks, avgs = c["week_kw"].max(axis=1), c["week_kw"].mean(axis=1)
        xs = DAY_SHORT
        fig.add_trace(go.Bar(x=xs, y=peaks, name="Daily Peak Demand",
                             marker_color=["#2563eb" if i == c["dow"] else "#93c5fd" for i in range(7)],
                             hovertemplate="%{x}: %{y:,.0f} kW<extra>Peak</extra>"))
        fig.add_trace(go.Scatter(x=xs, y=avgs, mode="lines+markers", name="Daily Average Demand",
                                 line=dict(color="#1d4ed8", width=3, shape="spline", smoothing=1.0),
                                 marker=dict(size=6, color="#1d4ed8")))
        ymax = max(float(peaks.max()), cutoff)
        ticks = None
    else:
        xs, ys = hours, np.asarray(c["day_kw"], dtype=float)
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers" if mode == "Real-Time" else "lines", name="Actual / Forecast Demand",
            line=dict(color="#2563eb", width=3, shape="spline" if mode == "Real-Time" else "hv", smoothing=0.8),
            marker=dict(size=6, color="#1d4ed8"),
            hovertemplate="%{x}: %{y:,.0f} kW<extra></extra>"))
        sel = int(c["hour"])
        fig.add_trace(go.Scatter(x=[xs[sel]], y=[float(ys[sel])], mode="markers", name="Selected Hour",
                                 marker=dict(size=14, color="#f97316", symbol="star", line=dict(color="#ffffff", width=1))))
        ymax = max(float(ys.max()), cutoff)
        ticks = hours[::2]
    fig.add_trace(go.Scatter(x=xs, y=[cutoff] * len(xs), mode="lines", name="Max Demand Threshold",
                             line=dict(color="#dc2626", width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=[safe] * len(xs), mode="lines", name="Safety Limit",
                             line=dict(color="#f59e0b", width=1.5, dash="dot")))
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=10, color="#0f172a")),
        margin=dict(t=12, b=62, l=48, r=16), height=265,
        yaxis=dict(range=[0, ymax * 1.15], gridcolor="#e2e8f0", tickfont=dict(size=10, color="#0f172a"), title="kW"),
        xaxis=dict(gridcolor="#f1f5f9", tickfont=dict(size=10, color="#0f172a"), tickangle=0,
                   **({"tickmode": "array", "tickvals": ticks} if ticks else {})),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    )
    if mode == "Daily":
        peaks = c["week_kw"].max(axis=1)
        pi, li = int(np.argmax(peaks)), int(np.argmin(peaks))
        rows = [
            ("Peak Day", f"{DAY_NAMES[pi]} ({peaks[pi]:,.0f} kW)"),
            ("Lowest Peak Day", f"{DAY_NAMES[li]} ({peaks[li]:,.0f} kW)"),
            ("Weekly Peak Variance", f"{peaks[pi] - peaks[li]:,.0f} kW ({(peaks[pi] - peaks[li]) / peaks[pi] * 100:.1f}%)"),
            ("Avg Daily Energy", f"{c['kwh_per_day'].mean():,.0f} kWh"),
            ("Days Above Safety Limit", f"{int((peaks > safe).sum())} of 7 (limit {safe:,.0f} kW)"),
            (f"Selected Day ({DAY_SHORT[c['dow']]})", f"{peaks[c['dow']]:,.0f} kW peak | {money(c['day_cost'])}"),
        ]
    else:
        ys = np.asarray(c["day_kw"], dtype=float)
        pi, li = int(np.argmax(ys)), int(np.argmin(ys))
        rows = [
            ("Peak Time", f"{hours[pi]} ({ys[pi]:,.0f} kW)"),
            ("Low Demand Time", f"{hours[li]} ({ys[li]:,.0f} kW)"),
            ("Demand Variance", f"{ys[pi] - ys[li]:,.0f} kW ({(ys[pi] - ys[li]) / ys[pi] * 100:.1f}%)"),
            ("Average Load / Load Factor", f"{ys.mean():,.0f} kW | LF {ys.mean() / ys[pi]:.2f}"),
            ("Hours Above Safety Limit", f"{int((ys > safe).sum())} h (limit {safe:,.0f} kW)"),
            (f"Selected Hour ({hours[c['hour']]})", f"{c['forecast_kw']:,.0f} kW ({c['forecast_kw'] / cutoff * 100:.0f}% of cutoff)"),
        ]
    table = tidy_df(pd.DataFrame(rows, columns=["Demand Analysis", "Value"]))
    title = f"### Max vs Actual Demand\n*Comparison of peak demand against actual usage over time ({mode.lower()} view, {DAY_NAMES[c['dow']]})*"
    return fig, table, title


def make_feature_importance_fig():
    imp = MODEL_STATE["importance_df"].copy()
    imp["Label"] = imp["Feature"].map(humanize_feature)
    fig = go.Figure(go.Bar(
        x=imp["Importance"], y=imp["Label"], orientation="h", marker=dict(color="#2563eb"),
        hovertemplate="%{y}: %{x:.4f} kWh MAE increase<extra></extra>"))
    fig.update_layout(
        title=dict(text=f"Permutation Importance - {MODEL_STATE['best_name']}", font=dict(size=13)),
        margin=dict(t=40, b=30, l=175, r=20), height=330, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        xaxis=dict(gridcolor="#e2e8f0", title="Increase in MAE when feature is shuffled (kWh)"),
        yaxis=dict(automargin=True, tickfont=dict(size=11, color="#0f172a")),
    )
    return fig


def make_peak_breakdown(c):
    rows, names, energy, peaks = [], [], [], []
    total = float(c["day_kw"].sum())
    for name, hrs in LOAD_BLOCKS.items():
        seg = c["day_kw"][hrs]
        cost = float((seg * c["tariff_arr"][hrs]).sum())
        mult = np.mean([tariff_multiplier(h) for h in hrs])
        rows.append({
            "Load Block": name, "Energy (kWh)": f"{seg.sum():,.0f}", "Share": f"{seg.sum() / total * 100:.1f}%",
            "Peak kW": f"{seg.max():,.0f}", "Avg kW": f"{seg.mean():,.0f}", "Tariff": f"x{mult:.2f}", "Cost": money(cost),
        })
        names.append(name); energy.append(float(seg.sum())); peaks.append(float(seg.max()))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=energy, name="Energy (kWh)",
                         marker_color=["#93c5fd", "#60a5fa", "#3b82f6", "#1d4ed8", "#bfdbfe"]))
    fig.add_trace(go.Scatter(x=names, y=peaks, name="Peak kW", yaxis="y2", mode="lines+markers",
                             line=dict(color="#dc2626", width=2), marker=dict(size=7)))
    fig.update_layout(
        title=dict(text=f"Peak Load Breakdown - {DAY_NAMES[c['dow']]}", font=dict(size=13)),
        margin=dict(t=40, b=70, l=55, r=55), height=330, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        yaxis=dict(title="kWh", gridcolor="#e2e8f0"), yaxis2=dict(title="kW", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=-0.3, x=0.5, xanchor="center", font=dict(size=10)),
    )
    return fig, tidy_df(pd.DataFrame(rows))


def build_advisory_df(c):
    h, rate = c["hour"], c["rate"]
    win = tariff_window(h)
    rate_now = rate * tariff_multiplier(h)
    peak_cost = float((c["day_kw"][18:23] * c["tariff_arr"][18:23]).sum())
    kw = c["forecast_kw"]
    if c["pf"] < c["cfg"]["target_pf"]:
        kvar_fix = kw * (np.tan(np.arccos(c["pf"])) - np.tan(np.arccos(c["cfg"]["target_pf"])))
        pf_gap = f"PF {c['pf']:.2f} is below target {c['cfg']['target_pf']:.2f}: install about {kvar_fix:,.0f} kVAR of capacitor correction."
    else:
        pf_gap = f"PF {c['pf']:.2f} meets target {c['cfg']['target_pf']:.2f}: no correction required."
    headroom = c["cfg"]["peak_cutoff_kw"] - c["peak_kw"]
    return tidy_df(pd.DataFrame([
        {"Category": "Tariff & Cost",
         "Guidance": f"{win} window at {CURRENCY}{rate_now:.2f}/kWh | selected-hour cost {money(kw * rate_now)} | daily cost {money(c['day_cost'])}."},
        {"Category": "Peak-Window Exposure",
         "Guidance": f"Evening peak (18:00-22:00) draws {c['peak_window_kwh']:,.0f} kWh ({c['peak_window_kwh'] / c['day_kwh'] * 100:.0f}% of the day) costing {money(peak_cost)}."},
        {"Category": "Load Shifting Action",
         "Guidance": (f"Move ~{c['shift_kwh']:,.0f} kWh (20% of peak load) into 23:00-05:00."
                      if win == "Peak" else
                      f"Current hour is {win.lower()}: schedule heavy loads now; pre-shift ~{c['shift_kwh']:,.0f} kWh out of 18:00-22:00.")},
        {"Category": "Appliance Coordination",
         "Guidance": (f"{c['appl']} active appliances: stagger start times to avoid coincident demand spikes."
                      if c["appl"] >= 4 else f"{c['appl']} active appliances: maintain steady load.")},
        {"Category": "Space & HVAC Strategy",
         "Guidance": (f"{c['size']:,.0f} sq. ft.: isolate unused zones and optimise HVAC setpoints."
                      if c["size"] >= 1800 else f"{c['size']:,.0f} sq. ft.: check standby power and ventilation.")},
        {"Category": "Demand Control",
         "Guidance": (f"Peak {c['peak_kw']:,.0f} kW leaves {headroom:,.0f} kW headroom below the {c['cfg']['peak_cutoff_kw']:,.0f} kW cutoff."
                      if headroom >= 0 else f"Peak {c['peak_kw']:,.0f} kW EXCEEDS the cutoff by {-headroom:,.0f} kW: curtail or shed non-critical load.")},
        {"Category": "Power Factor", "Guidance": pf_gap},
        {"Category": "Potential Gain", "Guidance": f"Estimated {money(c['shift_savings'])} per day ({money(c['shift_savings'] * 30)} per month) from peak-aware scheduling."},
    ]))


def build_config_status_df(c):
    cfg, acct_alerts = c["cfg"], c["alerts"]
    util = c["util_pct"]
    hours_over = int((c["day_kw"] > c["safe_limit"]).sum())
    return tidy_df(pd.DataFrame([
        {"Setting Parameter": "Peak Demand Cutoff Threshold", "Configured Value": f"{cfg['peak_cutoff_kw']:,.0f} kW",
         "Live Reading": f"Peak {c['peak_kw']:,.0f} kW ({util:.0f}% utilised)",
         "Status": "BREACHED" if util > 100 else "Active Control"},
        {"Setting Parameter": "Safety Buffer Margin", "Configured Value": f"{cfg['safety_margin_pct']:.1f} % (limit {c['safe_limit']:,.0f} kW)",
         "Live Reading": f"{hours_over} h above safety limit", "Status": "Within Margin" if hours_over == 0 else "Warning"},
        {"Setting Parameter": "Target Power Factor Setpoint", "Configured Value": f"{cfg['target_pf']:.2f}",
         "Live Reading": f"Zone PF {c['pf']:.2f}", "Status": "Optimal" if c["pf"] >= cfg["target_pf"] else "Below Target"},
        {"Setting Parameter": "Daily Cost Budget", "Configured Value": money(cfg["daily_budget"]),
         "Live Reading": f"Forecast {money(c['day_cost'])}", "Status": "Within Budget" if c["day_cost"] <= cfg["daily_budget"] else "Over Budget"},
        {"Setting Parameter": "Alert Routing (active account)", "Configured Value": c["name"],
         "Live Reading": ", ".join(k.upper() for k, v in acct_alerts.items() if v) or "None",
         "Status": "Armed" if any(acct_alerts.values()) else "Muted"},
    ]))


def make_actual_vs_pred_fig():
    preds = MODEL_STATE["best_model"].predict(X_test)
    df = pd.DataFrame({"t": test_timestamps.values, "Actual": y_test.values, "Predicted": preds}).groupby("t").mean().tail(168)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Actual"], name="Actual kWh", line=dict(color="#0f172a", width=1.8)))
    fig.add_trace(go.Scatter(x=df.index, y=df["Predicted"], name="Predicted kWh", line=dict(color="#2563eb", width=2.4, dash="dot")))
    fig.update_layout(
        title=dict(text=f"Hold-out Forecast vs Actual (last 7 days) - {MODEL_STATE['best_name']}", font=dict(size=13)),
        margin=dict(t=40, b=60, l=50, r=20), height=300, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        yaxis=dict(title="kWh / facility-hour", gridcolor="#e2e8f0"), xaxis=dict(gridcolor="#f1f5f9"),
        legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center", font=dict(size=10)),
    )
    return fig


def ethics_matrix_df(c):
    mode = c["mode"]
    granularity = {
        "Real-Time": "ELEVATED - live per-hour view exposes occupancy rhythm; switch Data Mode to Hourly/Daily to reduce",
        "Hourly": "REDUCED - hourly aggregation active",
        "Daily": "MINIMAL - daily aggregation only, no intra-day pattern exposed",
    }[mode]
    alerts_on = sum(c["alerts"].values())
    return tidy_df(pd.DataFrame([
        {"Ethical Dimension": "Daily Routine Privacy",
         "Risk": "Granular smart-meter readings reveal occupancy and daily routines.",
         "Mitigation Strategy": "Use aggregated time intervals rather than minute-by-minute tracking.",
         "Live Control Status": granularity},
        {"Ethical Dimension": "Utility Surveillance",
         "Risk": "Continuous telemetry logging risks unauthorised profiling by third parties.",
         "Mitigation Strategy": "Enforce strict user consent, strip metadata identifiers, no external telemetry export.",
         "Live Control Status": f"ACTIVE - data held in session memory only; audit logs carry operator '{c['name']}' only"},
        {"Ethical Dimension": "Algorithmic Control",
         "Risk": "Automated models must not disconnect critical loads without user consent.",
         "Mitigation Strategy": "Provide advisories and manual setpoint controls; never auto-shed load.",
         "Live Control Status": f"ADVISORY-ONLY - {alerts_on} of 3 alert channels enabled; all actions require operator confirmation"},
        {"Ethical Dimension": "Model Transparency",
         "Risk": "Opaque forecasts erode operator trust and hide bias.",
         "Mitigation Strategy": "Publish validation metrics and feature importance for the production model.",
         "Live Control Status": f"AVAILABLE - {MODEL_STATE['best_name']} (see Analytics and Reports tabs)"},
        {"Ethical Dimension": "Data Minimisation & Erasure",
         "Risk": "Profiles retained longer than needed increase exposure.",
         "Mitigation Strategy": "Store only name, role, zone and tariff; allow account deletion on request.",
         "Live Control Status": f"AVAILABLE - {len(USER_ACCOUNTS_DB)} accounts registered; Delete Account is enabled"},
        {"Ethical Dimension": "Fair Tariff Guidance",
         "Risk": "Load-shifting advice may burden households or sites that cannot shift load.",
         "Mitigation Strategy": "Frame savings as optional; show cost and comfort trade-offs transparently.",
         "Live Control Status": f"ACTIVE - potential saving shown as estimate ({money(c['shift_savings'])}/day)"},
    ]))


def account_directory_df(active_name=None):
    rows = []
    for name, a in USER_ACCOUNTS_DB.items():
        rows.append({
            "Avatar": initials_of(name), "Account": name, "Role": a["role"], "Department": a["department"],
            "Default Zone": a["zone"], "Rate / kWh": f"{a['rate']:.2f}", "Footprint (sq ft)": f"{a['size']:,.0f}",
            "Alerts": ", ".join(k.upper() for k, v in a["alerts"].items() if v) or "None",
            "Session": "ACTIVE" if name == active_name else "Registered", "Last Updated": a["updated"],
        })
    return pd.DataFrame(rows)


def _payload(name, message):
    a = USER_ACCOUNTS_DB[name]
    return (
        name, a["role"], a["zone"], a["rate"], a["size"],
        name, a["role"], a["department"], a["zone"], a["rate"], a["size"],
        a["alerts"]["peak"], a["alerts"]["pf"], a["alerts"]["cost"],
        gr.update(choices=list(USER_ACCOUNTS_DB.keys()), value=name),
        message,
    )


def _activate_and_trim(payload):
    ACTIVE_STATE["name"] = payload[5]
    return payload[2:]


def _clean_profile_args(role, dept, zone, rate, size):
    return (
        (str(role).strip() or "Operator"),
        dept if dept in DEPARTMENT_CHOICES else DEPARTMENT_CHOICES[0],
        zone if zone in ZONE_PROFILES else ZONE_CHOICES[0],
        min(100.0, max(0.0, _safe_float(rate, 11.50))),
        min(50000.0, max(100.0, _safe_float(size, 1500.0))),
    )


def select_account_ui(choice):
    if choice not in USER_ACCOUNTS_DB:
        choice = next(iter(USER_ACCOUNTS_DB))
    return _activate_and_trim(_payload(choice, f"Account **{choice}** loaded into the active session."))


def save_profile_ui(selected, name, role, dept, zone, rate, size, a_peak, a_pf, a_cost):
    if selected not in USER_ACCOUNTS_DB:
        selected = next(iter(USER_ACCOUNTS_DB))
    new_name = str(name).strip()
    if not new_name:
        return _activate_and_trim(_payload(selected, "Error: account name cannot be empty. No changes saved."))
    if new_name != selected and new_name in USER_ACCOUNTS_DB:
        return _activate_and_trim(_payload(selected, f"Error: an account named **{new_name}** already exists. No changes saved."))
    role, dept, zone, rate, size = _clean_profile_args(role, dept, zone, rate, size)
    updated = _acct(role, dept, zone, rate, size, bool(a_peak), bool(a_pf), bool(a_cost))
    rebuilt = {
        (new_name if k == selected else k): (updated if k == selected else v)
        for k, v in USER_ACCOUNTS_DB.items()
    }
    USER_ACCOUNTS_DB.clear()
    USER_ACCOUNTS_DB.update(rebuilt)
    return _activate_and_trim(_payload(new_name, f"Profile for **{new_name}** saved to USER_ACCOUNTS_DB."))


def create_account_ui(name, role, dept, zone, rate, size, a_peak, a_pf, a_cost):
    new_name = str(name).strip()
    current = next(iter(USER_ACCOUNTS_DB))
    if not new_name:
        return _activate_and_trim(_payload(current, "Error: enter an account name in the editor before creating a new account."))
    if new_name in USER_ACCOUNTS_DB:
        return _activate_and_trim(_payload(current, f"Error: **{new_name}** already exists. Use Save Changes to edit it."))
    role, dept, zone, rate, size = _clean_profile_args(role, dept, zone, rate, size)
    USER_ACCOUNTS_DB[new_name] = _acct(role, dept, zone, rate, size, bool(a_peak), bool(a_pf), bool(a_cost))
    return _activate_and_trim(_payload(new_name, f"New account **{new_name}** created and activated."))


def delete_account_ui(selected):
    if selected not in USER_ACCOUNTS_DB:
        selected = next(iter(USER_ACCOUNTS_DB))
        return _activate_and_trim(_payload(selected, "Error: selected account was not found."))
    if len(USER_ACCOUNTS_DB) <= 1:
        return _activate_and_trim(_payload(selected, "Error: the last remaining account cannot be deleted."))
    del USER_ACCOUNTS_DB[selected]
    fallback = next(iter(USER_ACCOUNTS_DB))
    return _activate_and_trim(_payload(fallback, f"Account **{selected}** deleted. Switched to **{fallback}**."))


def save_system_config(cutoff, margin, target_pf, budget):
    SYSTEM_CONFIG["peak_cutoff_kw"] = min(100000.0, max(100.0, _safe_float(cutoff, DEFAULT_CONFIG["peak_cutoff_kw"])))
    SYSTEM_CONFIG["safety_margin_pct"] = min(30.0, max(5.0, _safe_float(margin, DEFAULT_CONFIG["safety_margin_pct"])))
    SYSTEM_CONFIG["target_pf"] = min(0.99, max(0.80, _safe_float(target_pf, DEFAULT_CONFIG["target_pf"])))
    SYSTEM_CONFIG["daily_budget"] = max(0.0, _safe_float(budget, DEFAULT_CONFIG["daily_budget"]))
    return f"Configuration saved at {datetime.now():%H:%M:%S} and applied to all dashboard calculations."


def reset_system_config():
    SYSTEM_CONFIG.update(DEFAULT_CONFIG)
    c = SYSTEM_CONFIG
    return (c["peak_cutoff_kw"], c["safety_margin_pct"], c["target_pf"], c["daily_budget"],
            "Configuration reset to factory defaults.")


def refresh_cross_validation(n_splits):
    run_cross_validation(n_splits)
    return f"Cross-validation re-run complete ({int(n_splits)} folds). Production model: **{MODEL_STATE['best_name']}**."


def generate_audit_log(zone, mode, period, size, appliances, hour, dow, rate):
    name, role = get_active_identity()
    c = compute_core(name, zone, mode, period, size, appliances, hour, dow, rate, role)
    today = datetime.now().date()
    base_date = today + timedelta(days=(c["dow"] - today.weekday()) % 7)
    rows = []
    for h in range(24):
        kw = float(c["day_kw"][h])
        kva = kw / c["pf"]
        status = "Critical (> cutoff)" if kw > c["cfg"]["peak_cutoff_kw"] else ("Warning (> safety limit)" if kw > c["safe_limit"] else "Normal")
        rows.append({
            "Log ID": f"LOG-{base_date:%y%m%d}-{h:02d}",
            "Timestamp": f"{base_date} {h:02d}:00:00",
            "Operator": c["name"], "Role": c["role"], "Facility Zone": c["zone_name"],
            "Forecast kW": round(kw, 1), "kVA": round(kva, 1), "kVAR": round(kva * np.sin(np.arccos(c["pf"])), 1),
            "Power Factor": c["pf"], "Tariff Window": tariff_window(h),
            "Rate / kWh": round(float(c["tariff_arr"][h]), 2), "Hourly Cost": round(kw * float(c["tariff_arr"][h]), 2),
            "Cutoff Utilisation %": round(kw / c["cfg"]["peak_cutoff_kw"] * 100, 1), "Status": status,
        })
    df = pd.DataFrame(rows)
    safe_zone = c["zone_name"].replace(" ", "_").replace("-", "")
    path = os.path.join(tempfile.gettempdir(), f"EMS_Audit_Log_{safe_zone}_{datetime.now():%Y%m%d_%H%M%S}.csv")
    df.to_csv(path, index=False)
    n_flag = int((df["Status"] != "Normal").sum())
    msg = (f"Audit log generated for **{c['zone_name']}** ({DAY_NAMES[c['dow']]}) by **{c['name']}**: "
           f"{len(df)} records, {n_flag} flagged, total cost {money(df['Hourly Cost'].sum())}. Download below.")
    return tidy_df(df), path, msg


def _kpi_card(title, value, unit, badge, badge_cls, label, delta_pct=None, delta_txt=None, invert=False):
    if delta_txt is None:
        arrow = "↗" if delta_pct > 0.05 else ("↘" if delta_pct < -0.05 else "—")
        delta_txt = f"{arrow} {delta_pct:+.1f}%" if arrow != "—" else "— 0.0%"
    good = (delta_pct or 0) <= 0 if invert else (delta_pct or 0) >= 0
    color = "#6EE7B7" if good else "#FCA5A5"
    return f"""<div class="kpi-gradient-card">
<div class="kpi-header-line"><span class="kpi-metric-title">{title}</span><span class="kpi-badge {badge_cls}">{badge}</span></div>
<div class="kpi-metric-value">{value} <span style="font-size: 13px; font-weight: normal;">{unit}</span></div>
<div class="kpi-footer-line"><span>{label}</span><span style="color: {color};">{delta_txt}</span></div></div>"""


def _info_card(title, value, sub):
    return f'<div class="kpi-light-card"><div class="t">{title}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def build_kpi_html(c):
    cfg = c["cfg"]
    load_badge = {"normal": ("normal", ""), "warning": ("warning", "warn"), "critical": ("critical", "crit")}[c["load_status"]]
    kwh_d = c["kwh_delta_pct"]
    kwh_badge = ("high", "warn") if kwh_d > 5 else (("low", "good") if kwh_d < -5 else ("normal", ""))
    kvar_badge = ("excess", "warn") if c["kvar_delta_pct"] > 5 else ("normal", "")
    pf_ok = c["pf"] >= cfg["target_pf"]
    pf_gap = c["pf"] - cfg["target_pf"]

    alert_msgs = []
    if c["alerts"]["peak"]:
        if c["forecast_kw"] > cfg["peak_cutoff_kw"]:
            alert_msgs.append(("crit", f"PEAK ALERT: forecast {c['forecast_kw']:,.0f} kW at {c['hour']:02d}:00 exceeds the {cfg['peak_cutoff_kw']:,.0f} kW cutoff."))
        elif c["peak_kw"] > c["safe_limit"]:
            alert_msgs.append(("warn", f"PEAK WARNING: daily peak {c['peak_kw']:,.0f} kW is above the safety limit of {c['safe_limit']:,.0f} kW."))
    if c["alerts"]["pf"] and not pf_ok:
        alert_msgs.append(("warn", f"PF ALERT: {c['zone_name']} runs at {c['pf']:.2f}, below the {cfg['target_pf']:.2f} target."))
    if c["alerts"]["cost"] and c["day_cost"] > cfg["daily_budget"]:
        alert_msgs.append(("warn", f"COST ALERT: forecast daily cost {money(c['day_cost'])} exceeds the {money(cfg['daily_budget'])} budget."))
    if not alert_msgs:
        muted = "" if any(c["alerts"].values()) else " (all alert channels muted for this account)"
        alert_msgs.append(("ok", f"All monitored parameters are within configured limits{muted}."))
    banner = "".join(f'<div class="ems-alert {cls}">{html.escape(msg)}</div>' for cls, msg in alert_msgs)

    row1 = "".join([
        _kpi_card("kVA", f"{c['kva']:,.1f}", "kVA", load_badge[0], load_badge[1], "Apparent Power", c["kva_delta_pct"]),
        _kpi_card("kWh", f"{c['period_kwh']:,.1f}", "kWh", kwh_badge[0], kwh_badge[1], f"Energy ({c['period']})", kwh_d),
        _kpi_card("kVAR", f"{c['kvar']:,.1f}", "kVAR", kvar_badge[0], kvar_badge[1], "Reactive Power", c["kvar_delta_pct"], invert=True),
        _kpi_card("PF", f"{c['pf']:.2f}", "", "optimal" if pf_ok else "below target", "good" if pf_ok else "warn",
                  f"Target {cfg['target_pf']:.2f}", pf_gap, delta_txt=f"{'↗' if pf_gap > 0 else ('↘' if pf_gap < 0 else '—')} {pf_gap:+.2f}"),
    ])
    row2 = "".join([
        _info_card("Estimated Cost", money(c["period_cost"]), f"{c['period']} at {CURRENCY}{c['rate']:.2f}/kWh base (time-of-use)"),
        _info_card("Peak Demand", f"{c['peak_kw']:,.0f} kW", f"{c['util_pct']:.0f}% of {cfg['peak_cutoff_kw']:,.0f} kW cutoff"),
        _info_card("Selected-Hour Forecast", f"{c['forecast_kw']:,.0f} kW", f"{DAY_NAMES[c['dow']]} {c['hour']:02d}:00 | {tariff_window(c['hour'])} tariff"),
        _info_card("Potential Savings", f"{money(c['shift_savings'])}/day", "from shifting 20% of peak-window load"),
    ])
    return f'{banner}<div class="kpi-grid-4">{row1}</div><div class="kpi-grid-4">{row2}</div>'


def master_update_pipeline(selected_zone, display_mode, time_period, home_size_sqft,
                           active_appliances, hour_val, day_of_week, rate_per_kwh):
    active_name, active_role = get_active_identity()
    c = compute_core(active_name, selected_zone, display_mode, time_period, home_size_sqft,
                     active_appliances, hour_val, day_of_week, rate_per_kwh, active_role)
    safe_name, safe_role = html.escape(c["name"]), html.escape(c["role"])
    cfg = c["cfg"]

    greeting_md = f"## Hello, {safe_name}!\nWhat are you looking for today?"
    kpi_html = build_kpi_html(c)
    sidebar_html = f"""
<div class="profile-card-bottom">
<div style="font-weight: 700; font-size: 13px; color: #ffffff;">{safe_name}</div>
<div style="font-size: 11px; color: #93c5fd;">{safe_role}</div>
<div style="margin-top: 8px; width: 30px; height: 30px; border-radius: 50%; background: #2563eb; color: #ffffff; display: flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 700;">{html.escape(initials_of(c['name']))}</div>
</div>"""

    donut_fig, zone_df, donut_title = make_donut_chart(c)
    line_fig, demand_df, demand_title = make_demand_chart(c)
    feat_fig = make_feature_importance_fig()
    advisory_df = build_advisory_df(c)
    peak_fig, peak_df = make_peak_breakdown(c)
    config_df = build_config_status_df(c)

    config_summary_md = f"""
### System Operational Parameters
- **Target Facility:** {c['zone_name']} (multiplier {c['zone']['mult']:.2f}, PF {c['pf']:.2f})
- **Facility Footprint:** {c['size']:,.0f} sq. ft. | **Active Appliances:** {c['appl']} units
- **Simulated Slot:** {DAY_NAMES[c['dow']]} {c['hour']:02d}:00 | **View:** {c['mode']} / {c['period']}
- **Base Electricity Rate:** {CURRENCY}{c['rate']:.2f} per kWh
- **Effective Demand Limit:** {c['safe_limit']:,.0f} kW (cutoff {cfg['peak_cutoff_kw']:,.0f} kW minus {cfg['safety_margin_pct']:.1f}% buffer)
"""
    acct = USER_ACCOUNTS_DB[c["name"]]
    alert_txt = ", ".join(k.upper() for k, v in c["alerts"].items() if v) or "None"
    profile_md = f"""
### Active User Profile & Access Privileges
- **Account Name:** {safe_name}
- **Role:** {safe_role}
- **Department:** {html.escape(acct['department'])}
- **Active Zone Scope:** {c['zone_name']}
- **Enabled Alert Channels:** {alert_txt}
- **Registered Accounts:** {len(USER_ACCOUNTS_DB)}
- **Session Status:** Authenticated (Active)
"""
    return (
        greeting_md, kpi_html, sidebar_html,
        donut_title, donut_fig, zone_df,
        demand_title, line_fig, demand_df,
        feat_fig, advisory_df, peak_fig, peak_df,
        config_summary_md, config_df,
        tidy_df(MODEL_STATE["cv_df"]), make_actual_vs_pred_fig(), MODEL_STATE["cv_status"],
        profile_md, tidy_df(account_directory_df(c["name"])), ethics_matrix_df(c),
    )


NAV_KEYS = ["dash", "analytics", "config", "reports", "ethics", "manual"]
HEADER_VISIBLE_VIEWS = {"dash", "analytics"}


def switch_and_highlight(target_view):
    target = target_view if target_view in NAV_KEYS else "dash"
    show_header = target in HEADER_VISIBLE_VIEWS
    visibility = tuple(gr.update(visible=(k == target)) for k in NAV_KEYS)
    buttons = tuple(gr.update(variant="primary" if k == target else "secondary") for k in NAV_KEYS)
    header = (gr.update(visible=show_header), gr.update(visible=show_header), gr.update(visible=show_header))
    return visibility + buttons + header


def reveal_audit_outputs():
    return gr.update(visible=True), gr.update(visible=True)


custom_css = """
:root, .gradio-container, .dark {
    --slider-color: #2563eb !important;
    --color-accent: #2563eb !important;
    --color-accent-soft: #dbeafe !important;
    --checkbox-background-color-selected: #2563eb !important;
    --checkbox-border-color-selected: #2563eb !important;
    --input-border-color-focus: #3b82f6 !important;
}
html, body, .gradio-container, .main {
    background-color: #f8fafc !important; color: #0f172a !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
}
footer { display: none !important; }
.ems-sidebar-container {
    background: linear-gradient(180deg, #0f172a 0%, #1e3a8a 100%) !important;
    border-radius: 16px !important; padding: 22px 14px !important; color: #ffffff !important;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.25) !important;
}
.brand-title { font-size: 18px; font-weight: 800; color: #ffffff !important; margin-bottom: 2px; }
.brand-sub { font-size: 11px; color: #93c5fd !important; margin-bottom: 24px; }
.nav-tab-btn, .nav-tab-btn button {
    width: 100% !important; text-align: left !important; justify-content: flex-start !important;
    margin-bottom: 8px !important; border-radius: 8px !important; font-size: 13px !important; font-weight: 600 !important;
    background: rgba(255, 255, 255, 0.08) !important; color: #cbd5e1 !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
}
.nav-tab-btn.primary, .nav-tab-btn button.primary {
    background: #2563eb !important; color: #ffffff !important; font-weight: 700 !important; border: none !important;
}
.profile-card-bottom {
    margin-top: 180px; padding: 14px; background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 12px;
}
.solid-card-panel {
    background-color: #ffffff !important; border: 1px solid #e2e8f0 !important; border-radius: 14px !important;
    padding: 18px 20px !important; margin-bottom: 14px !important;
}
.light-blue-btn, .light-blue-btn button {
    background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%) !important; color: #ffffff !important;
    font-weight: 700 !important; border-radius: 8px !important; border: none !important;
}
.danger-btn, .danger-btn button {
    background: #ffffff !important; color: #b91c1c !important; border: 1px solid #fca5a5 !important;
    font-weight: 700 !important; border-radius: 8px !important;
}
.kpi-grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 10px 0 12px 0; }
.kpi-gradient-card {
    background: linear-gradient(135deg, #1d4ed8 0%, #1e3a8a 100%) !important; border-radius: 12px;
    padding: 16px 18px; color: #ffffff !important;
}
.kpi-light-card {
    background: #ffffff; border: 1px solid #bfdbfe; border-left: 4px solid #3b82f6; border-radius: 12px;
    padding: 12px 16px;
}
.kpi-light-card .t { font-size: 11px; font-weight: 700; color: #1d4ed8; text-transform: uppercase; }
.kpi-light-card .v { font-size: 20px; font-weight: 800; color: #0f172a; margin: 4px 0 2px 0; }
.kpi-light-card .s { font-size: 11px; color: #475569; }
.kpi-header-line { display: flex; justify-content: space-between; align-items: center; }
.kpi-badge { font-size: 9px; font-weight: 700; padding: 2px 7px; border-radius: 10px; background: rgba(255, 255, 255, 0.2); color: #ffffff; }
.kpi-badge.warn { background: #f59e0b; } .kpi-badge.crit { background: #dc2626; } .kpi-badge.good { background: #16a34a; }
.kpi-metric-title { font-size: 11px; font-weight: 700; color: #bfdbfe !important; text-transform: uppercase; }
.kpi-metric-value { font-size: 22px; font-weight: 800; margin: 6px 0 4px 0; color: #ffffff !important; }
.kpi-footer-line { display: flex; justify-content: space-between; font-size: 11px; color: #e2e8f0 !important; font-weight: 500 !important; }
.ems-alert { border-radius: 10px; padding: 9px 14px; margin: 6px 0; font-size: 12.5px; font-weight: 600; }
.ems-alert.ok { background: #ecfdf5; color: #166534; border: 1px solid #bbf7d0; }
.ems-alert.warn { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
.ems-alert.crit { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }
"""

first_user, _first_role = get_active_identity()
fa = USER_ACCOUNTS_DB[first_user]

with gr.Blocks(title="EMS Control - Energy Management") as demo:
    gr.HTML(f"<style>{custom_css}</style>")
    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=220, elem_classes=["ems-sidebar-container"]):
            gr.HTML('<div class="brand-title">EMS Control</div><div class="brand-sub">Energy Management</div>')
            btn_nav_dash = gr.Button("Dashboard", variant="primary", elem_classes=["nav-tab-btn"])
            btn_nav_analytics = gr.Button("Analytics", variant="secondary", elem_classes=["nav-tab-btn"])
            btn_nav_config = gr.Button("Configuration", variant="secondary", elem_classes=["nav-tab-btn"])
            btn_nav_reports = gr.Button("Reports", variant="secondary", elem_classes=["nav-tab-btn"])
            btn_nav_ethics = gr.Button("Settings & Profile", variant="secondary", elem_classes=["nav-tab-btn"])
            btn_nav_manual = gr.Button("User Manual", variant="secondary", elem_classes=["nav-tab-btn"])
            sidebar_profile_out = gr.HTML()

        with gr.Column(scale=10):
            greeting_out = gr.Markdown(visible=True)
            with gr.Group(elem_classes=["solid-card-panel"], visible=True) as global_filter_panel:
                with gr.Row():
                    filter_device = gr.Dropdown(choices=ZONE_CHOICES, value=fa["zone"], label="Select Device")
                    display_mode = gr.Dropdown(choices=["Real-Time", "Hourly", "Daily"], value="Real-Time", label="Data Mode")
                    time_period = gr.Dropdown(choices=list(PERIOD_DAYS.keys()), value="Today", label="Time Period")
                    day_in = gr.Dropdown(choices=[(d, i) for i, d in enumerate(DAY_NAMES)], value=3, label="Day of Week")
                with gr.Row():
                    home_size_in = gr.Number(label="Facility Size (sq. ft.)", value=fa["size"], minimum=100, maximum=50000)
                    appliances_in = gr.Slider(minimum=1, maximum=10, step=1, value=4, label="Active Appliances")
                    hour_in = gr.Slider(minimum=0, maximum=23, step=1, value=18, label="Hour of Day (0-23)")
                    rate_in = gr.Number(label="Electricity Rate (per kWh)", value=fa["rate"], minimum=0.0, maximum=100.0)
                    apply_btn = gr.Button("Apply Filter", variant="primary", elem_classes=["light-blue-btn"])

            kpi_out = gr.HTML(visible=True)

            with gr.Group(visible=True) as view_dash:
                with gr.Row():
                    with gr.Column(scale=6):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            donut_title_out = gr.Markdown()
                            donut_out = gr.Plot(show_label=False)
                            zone_table_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])
                    with gr.Column(scale=6):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            demand_title_out = gr.Markdown()
                            line_out = gr.Plot(show_label=False)
                            demand_table_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])

            with gr.Group(visible=False) as view_analytics:
                with gr.Row():
                    with gr.Column(scale=6):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            gr.Markdown("### Feature Importance Analytics\n*Permutation importance computed on the hold-out set for the production model.*")
                            feat_imp_out = gr.Plot(show_label=False)
                    with gr.Column(scale=6):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            gr.Markdown("### Peak Load Breakdown\n*Energy, peak kW and tariff cost by load block for the selected day.*")
                            peak_fig_out = gr.Plot(show_label=False)
                            peak_table_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])
                with gr.Group(elem_classes=["solid-card-panel"]):
                    gr.Markdown("### Load & Tariff Shifting Advisory")
                    advisory_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])

            with gr.Group(visible=False) as view_config:
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            gr.Markdown("### Interactive Threshold Adjusters")
                            peak_cutoff_in = gr.Number(label="Max Demand Cutoff (kW)", value=SYSTEM_CONFIG["peak_cutoff_kw"], minimum=100)
                            safety_margin_in = gr.Slider(label="Safety Buffer Margin (%)", minimum=5, maximum=30, step=0.5, value=SYSTEM_CONFIG["safety_margin_pct"])
                            target_pf_in = gr.Slider(label="Target Power Factor Setpoint", minimum=0.80, maximum=0.99, step=0.01, value=SYSTEM_CONFIG["target_pf"])
                            budget_in = gr.Number(label=f"Daily Cost Budget ({CURRENCY})", value=SYSTEM_CONFIG["daily_budget"], minimum=0)
                            with gr.Row():
                                save_config_btn = gr.Button("Save System Configuration", variant="primary", elem_classes=["light-blue-btn"])
                                reset_config_btn = gr.Button("Reset to Defaults", variant="secondary")
                            config_status_out = gr.Markdown()
                    with gr.Column(scale=7):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            gr.Markdown("### Active System Configuration Status")
                            config_summary_out = gr.Markdown()
                            config_table_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])

            with gr.Group(visible=False) as view_reports:
                with gr.Group(elem_classes=["solid-card-panel"]):
                    gr.Markdown("### Machine Learning Model Cross-Validation Report")
                    cv_status_out = gr.Markdown()
                    metrics_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])
                    with gr.Row():
                        cv_folds_in = gr.Slider(minimum=2, maximum=8, step=1, value=4, label="Cross-Validation Folds (TimeSeriesSplit)")
                        rerun_cv_btn = gr.Button("Re-run Cross-Validation", variant="primary", elem_classes=["light-blue-btn"])
                    cv_msg_out = gr.Markdown()
                    avp_out = gr.Plot(show_label=False)
                with gr.Group(elem_classes=["solid-card-panel"]):
                    gr.Markdown("### Operational Audit Log")
                    export_report_btn = gr.Button("Generate Operational Audit Log CSV", variant="primary", elem_classes=["light-blue-btn"])
                    audit_status_out = gr.Markdown()
                    audit_table_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"], visible=False)
                    download_file_out = gr.File(label="Download Generated CSV Report", visible=False)

            with gr.Group(visible=False) as view_ethics:
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            gr.Markdown("### User Account Switcher")
                            account_selector = gr.Dropdown(choices=list(USER_ACCOUNTS_DB.keys()), value=first_user, label="Select Saved User Account")
                            load_account_btn = gr.Button("Switch Active Account", variant="primary", elem_classes=["light-blue-btn"])
                            account_status_out = gr.Markdown()
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            profile_summary_out = gr.Markdown()
                    with gr.Column(scale=7):
                        with gr.Group(elem_classes=["solid-card-panel"]):
                            gr.Markdown("### Live Profile & Preferences Editor")
                            with gr.Row():
                                ed_name = gr.Textbox(label="Name", value=first_user)
                                ed_role = gr.Textbox(label="Role", value=fa["role"])
                            with gr.Row():
                                ed_dept = gr.Dropdown(choices=DEPARTMENT_CHOICES, value=fa["department"], label="Department")
                                ed_zone = gr.Dropdown(choices=ZONE_CHOICES, value=fa["zone"], label="Default Facility Zone")
                            with gr.Row():
                                ed_rate = gr.Number(label="Electricity Rate (per kWh)", value=fa["rate"], minimum=0, maximum=100)
                                ed_size = gr.Number(label="Facility Footprint (sq. ft.)", value=fa["size"], minimum=100, maximum=50000)
                            with gr.Row():
                                ed_peak = gr.Checkbox(label="Peak demand alerts", value=fa["alerts"]["peak"])
                                ed_pf = gr.Checkbox(label="Power-factor alerts", value=fa["alerts"]["pf"])
                                ed_cost = gr.Checkbox(label="Cost budget alerts", value=fa["alerts"]["cost"])
                            with gr.Row():
                                save_profile_btn = gr.Button("Save Changes", variant="primary", elem_classes=["light-blue-btn"])
                                create_account_btn = gr.Button("Create New Account", variant="secondary")
                                delete_account_btn = gr.Button("Delete Account", variant="secondary", elem_classes=["danger-btn"])
                with gr.Group(elem_classes=["solid-card-panel"]):
                    gr.Markdown("### Registered System Accounts Directory")
                    directory_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])
                with gr.Accordion("Ethical AI Risk & Privacy Governance", open=False):
                    ethics_out = gr.Dataframe(interactive=False, wrap=True, elem_classes=["ems-table"])

            with gr.Group(visible=False) as view_manual:
                with gr.Group(elem_classes=["solid-card-panel"]):
                    gr.Markdown(
                        "## EMS Control - User Manual\n"
                        "Use **Dashboard** and **Analytics** to inspect demand curves, KPIs, feature importance, and load-shifting advisories; "
                        "**Configuration** to adjust thresholds and budgets; **Reports** to run cross-validation and export 24-hour CSV audit logs; "
                        "and **Settings & Profile** to switch accounts or review ethical and privacy controls."
                    )

    inputs_list = [filter_device, display_mode, time_period, home_size_in,
                   appliances_in, hour_in, day_in, rate_in]
    outputs_list = [
        greeting_out, kpi_out, sidebar_profile_out,
        donut_title_out, donut_out, zone_table_out,
        demand_title_out, line_out, demand_table_out,
        feat_imp_out, advisory_out, peak_fig_out, peak_table_out,
        config_summary_out, config_table_out,
        metrics_out, avp_out, cv_status_out,
        profile_summary_out, directory_out, ethics_out,
    ]
    nav_targets = [
        view_dash, view_analytics, view_config, view_reports, view_ethics, view_manual,
        btn_nav_dash, btn_nav_analytics, btn_nav_config, btn_nav_reports, btn_nav_ethics, btn_nav_manual,
        greeting_out, global_filter_panel, kpi_out,
    ]

    for btn, key in zip(
        [btn_nav_dash, btn_nav_analytics, btn_nav_config, btn_nav_reports, btn_nav_ethics, btn_nav_manual],
        NAV_KEYS,
    ):
        btn.click(fn=lambda k=key: switch_and_highlight(k), outputs=nav_targets).then(
            fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list
        )

    account_form_outputs = [
        filter_device, rate_in, home_size_in,
        ed_name, ed_role, ed_dept, ed_zone, ed_rate, ed_size,
        ed_peak, ed_pf, ed_cost,
        account_selector, account_status_out,
    ]
    editor_inputs = [account_selector, ed_name, ed_role, ed_dept, ed_zone, ed_rate, ed_size, ed_peak, ed_pf, ed_cost]

    load_account_btn.click(fn=select_account_ui, inputs=[account_selector], outputs=account_form_outputs).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)
    save_profile_btn.click(fn=save_profile_ui, inputs=editor_inputs, outputs=account_form_outputs).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)
    create_account_btn.click(fn=create_account_ui, inputs=editor_inputs[1:], outputs=account_form_outputs).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)
    delete_account_btn.click(fn=delete_account_ui, inputs=[account_selector], outputs=account_form_outputs).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)

    save_config_btn.click(fn=save_system_config, inputs=[peak_cutoff_in, safety_margin_in, target_pf_in, budget_in],
                          outputs=[config_status_out]).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)
    reset_config_btn.click(fn=reset_system_config,
                           outputs=[peak_cutoff_in, safety_margin_in, target_pf_in, budget_in, config_status_out]).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)

    rerun_cv_btn.click(fn=refresh_cross_validation, inputs=[cv_folds_in], outputs=[cv_msg_out]).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)
    export_report_btn.click(fn=generate_audit_log, inputs=inputs_list,
                            outputs=[audit_table_out, download_file_out, audit_status_out]).then(
        fn=reveal_audit_outputs, outputs=[audit_table_out, download_file_out]).then(
        fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)

    apply_btn.click(fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)
    demo.load(fn=master_update_pipeline, inputs=inputs_list, outputs=outputs_list)

if __name__ == "__main__":
    demo.launch(share=True)
