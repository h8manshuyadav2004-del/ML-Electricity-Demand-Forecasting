"""Limitations & Next Steps page: grounded caveats and production roadmap."""

from __future__ import annotations

import streamlit as st

from utils.data_loader import load_metrics

st.title("🧭 Limitations & Next Steps")
st.markdown(
    "Honest engineering caveats documented from the codebase and dataset, paired with concrete "
    "improvements required for multi-horizon operational deployment."
)

try:
    metrics = load_metrics()
except Exception as exc:
    st.error(f"Could not load model metadata: {exc}")
    st.stop()

ds = metrics["dataset_stats"]
mp = metrics["model_params"]

col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("Current Limitations")
    st.markdown(
        f"""
        - **1-hour-ahead rolling dependency:**
          `demand_rolling_mean_24hr` and `demand_rolling_std_24hr` depend on `Demand.shift(1)` (load at `t-1`). Multi-step horizons (e.g., day-ahead 24h scheduling) cannot use observed `t-1` demand directly and would require recursive rollout or ≥24h-shifted rolling features.
        - **Contemporaneous weather inputs:**
          Predictions at target hour `t` expect `Temperature` and `Humidity` for hour `t`. In live production, these must come from numerical weather forecasts (NWP), whose forecast error will compound load error.
        - **Dataset bounds & synthetic traits:**
          Raw `Temperature` is floored at `{ds['temperature_min']:.1f}°C` and capped at `{ds['temperature_max']:.1f}°C`, and `Humidity` is bounded to `[{ds['humidity_min']:.1f}%, {ds['humidity_max']:.1f}%]`. Transferring to another grid or climate outside these bounds—or outside India's holiday calendar (`holidays.IN`)—requires retraining.
        - **Early-stopping tree ceiling:**
          Training reached `best_iteration = {mp['best_iteration']}` out of `n_estimators = {mp['n_estimators']}` at `learning_rate = {mp['learning_rate']}`, indicating the model had not yet plateaued and could benefit from slightly higher tree budgets or tuned learning rates.
        """
    )

with col2:
    st.subheader("Realistic Next Steps")
    st.markdown(
        """
        - **Direct & recursive multi-step forecasting:**
          Train horizon-specific models (or recursive pipelines with lag updates) to issue 24-hour and 72-hour day-ahead schedules for grid dispatch.
        - **Probabilistic prediction intervals:**
          Add quantile regression (`objective='reg:quantileerror'` in XGBoost) or conformal prediction intervals around the point forecast to quantify reserve-margin uncertainty.
        - **Live weather forecast API integration:**
          Connect an automated weather forecast feed (e.g., Open-Meteo / IMD forecasts) with fallback caching so `Temperature` and `Humidity` inputs reflect real operational availability.
        - **Concept & data drift monitoring:**
          Track rolling 7-day MAE, residual bias, and feature distribution shifts (temperature extremes, load growth year-over-year) with automated retraining triggers.
        """
    )
