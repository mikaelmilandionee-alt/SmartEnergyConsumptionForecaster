# Dataset Schema & Feature Engineering Notes

**Maintainer:** ROMERO, MARY ERLIANCHE B.

## Overview

By default (`CSV_PATH = None`), the pipeline synthesizes 4 facilities across 4 floor sizes (`1,000.0`, `1,500.0`, `2,200.0`, and `3,200.0` sq. ft.), each with `720` hourly intervals (`24 * 30` hours starting `2026-09-01 00:00:00`, seed `42 + site_index`), producing `2,880` raw records. Optional external CSV files can be loaded via `CSV_PATH`.

After dropping rows with incomplete lag/rolling history, the dataset is split chronologically by timestamp at 80% (`2,224` training rows and `560` test rows, split at `2026-09-25 04:00:00`).

## Raw Input & Synthesized Columns

| Column | Type | Description |
| :--- | :--- | :--- |
| `site_id` | `int` | Facility identifier (`0` to `3` in default synthesis; defaults to `0` if omitted in CSV). |
| `timestamp` | `datetime64` | Hourly timestamp (`YYYY-MM-DD HH:MM:00`). |
| `home_size_sqft` | `float` | Facility floor area in square feet (`1,000.0`, `1,500.0`, `2,200.0`, `3,200.0`; defaults to `1500.0` in CSV mode). |
| `active_appliances` | `int` | Active electrical appliance count (`1` to `10`; defaults to `3` in CSV mode). |
| `kwh` | `float` | Target hourly electricity consumption in kilowatt-hours (`kWh`). |

## Engineered Model Features (`FEATURE_COLS`)

Lag and rolling features are computed strictly per `site_id` using `.shift()` so future values and cross-facility values do not leak into training rows:

- **Facility & Operational Inputs:** `home_size_sqft`, `active_appliances`.
- **Calendar & Peak Indicators:** `hour` (`0-23`), `day_of_week` (`0-6`), `is_weekend` (`1` for Saturday/Sunday), and `is_peak_hour` (`1` for `18:00-22:00`).
- **Cyclical Time Encodings:** `hour_sin` and `hour_cos` over a 24-hour cycle.
- **Per-Facility Lag & Rolling Features:** `kwh_lag_1h`, `kwh_lag_3h`, `kwh_lag_24h`, and `kwh_rolling_mean_6h` (`shift(1).rolling(window=6).mean()`).

## Privacy, Consent & Licensing

The default dataset is synthetically generated and contains no personally identifiable information (PII) or real occupant telemetry. When applying time-series energy forecasting to real facilities or households, granular meter intervals can reveal occupancy and daily routines; explicit consent, data minimization, time aggregation, session-scoped handling, and advisory-only controls should be maintained. Any external CSV used with `CSV_PATH` must have appropriate usage rights.
