# Dataset Schema & Feature Engineering Notes
**Maintainer:** ROMERO, MARY ERLIANCHE B.

## Overview
This project uses a reproducible 60-day hourly smart-home energy dataset (`1,440` records from `2026-09-01` to `2026-10-30`, seed `42`) structured as a tabular Pandas DataFrame or optional external CSV (`CSV_PATH`).

## Raw Input Columns

| Column | Type | Description |
| :--- | :--- | :--- |
| `timestamp` | `datetime64` | Hourly timestamp of the meter reading (`YYYY-MM-DD HH:00:00`). |
| `home_size_sqft` | `float` | Total floor area of the household or facility in square feet (default `1500.0`). |
| `active_appliances` | `int` | Count of active electrical appliances during the hour (`1` to `10`). |
| `kwh` | `float` | Target variable: electricity consumed during that hour in kilowatt-hours (`kWh`). |

## Engineered Model Features (`FEATURE_COLS`)

To prevent data leakage, all lag and rolling statistics are computed strictly using `.shift()` on past observations before applying an 80/20 chronological train-test split (`1,132` training rows, `284` test rows):

- **Calendar & Peak Indicators:** `hour` (`0–23`), `day_of_week` (`0–6`), `is_weekend` (`1` for Saturday/Sunday), `is_peak_hour` (`1` for `18:00–22:00`).
- **Cyclical Time Encodings:** `hour_sin` and `hour_cos` to preserve circular continuity between `23:00` and `00:00`.
- **Autoregressive Lag & Rolling Features:** `kwh_lag_1h`, `kwh_lag_3h`, `kwh_lag_24h`, and `kwh_rolling_mean_6h`.

## Privacy, Consent & Licensing
Because the default dataset is synthetically generated rather than collected from real households, it contains no personally identifiable information (PII) or occupant consent exposure in the training rows. When applying similar models to real smart-meter or facility data, explicit consent, data minimization, time aggregation, and local/privacy-preserving handling are necessary to prevent routine or occupancy inference. For licensing, follow your team's chosen repository license (or course submission terms) and ensure any external CSV uploaded via `CSV_PATH` has proper usage rights.
