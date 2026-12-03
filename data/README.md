# Dataset Notes — Smart Energy Consumption Forecaster (Topic #18)

## Overview
This project uses a reproducible synthetic smart home consumption dataset (`n = 3,000` records, seed `42`) designed for tabular regression with simplified time-series lag features on the Google Colab free tier.

## Schema
- `home_size_sqft` (int): Floor area in square feet (`350`–`2,800`)
- `appliance_count` (int): Number of active/tracked household appliances (`1`–`15`)
- `time_of_day_hour` (int): Hour of day (`0`–`23`)
- `is_weekend` (int): `1` for weekend (`~29%`), `0` for weekday (`~71%`)
- `lag_1h_kwh` (float): Energy usage from 1 hour prior (`kWh`)
- `lag_24h_kwh` (float): Energy usage from 24 hours prior (`kWh`)
- `kwh_usage` (float): Target hourly electricity consumption (`kWh`), with a `1.40x` multiplier during peak hours (`17:00`–`22:00`)

## Privacy, Consent & Licensing
Because the dataset is synthetically generated rather than scraped from real private households, there is no personal identifiable information (PII) or real occupant consent risk in the training rows. However, deploying similar models on real smart-meter data requires explicit user consent, aggregation, and privacy safeguards against routine inference.
