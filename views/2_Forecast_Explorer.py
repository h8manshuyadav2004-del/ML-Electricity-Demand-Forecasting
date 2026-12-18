"""Forecast Explorer page: interactive 2024 time-series inspection."""

from __future__ import annotations

from datetime import date

import streamlit as st

from utils.data_loader import compute_window_metrics, load_metrics, load_test_predictions
from utils.plotting import plot_forecast_series

st.title("📈 2024 Forecast Explorer")
st.markdown(
    "Explore hourly electricity demand across the untouched **2024 test year** (`8,783` hours). "
    "Compare actual load against XGBoost predictions and the 24-hour persistence baseline."
)

try:
    df = load_test_predictions()
    metrics = load_metrics()
except Exception as exc:
    st.error(f"Could not load test prediction data: {exc}")
    st.stop()

min_date = date(2024, 1, 1)
max_date = date(2024, 12, 31)

# Locate Diwali 2024 dynamically from India holiday calendar
holidays_2024 = metrics["dataset_stats"].get("holidays_2024", {})
diwali_date = date(2024, 10, 31)
for d_str, name in holidays_2024.items():
    if "diwali" in name.lower():
        diwali_date = date.fromisoformat(d_str)
        break

if "explorer_range" not in st.session_state:
    st.session_state.explorer_range = (date(2024, 1, 1), date(2024, 12, 31))

st.markdown("**Quick Date Presets**")
q1, q2, q3, q4 = st.columns(4)
if q1.button("📅 Full Year (2024)", use_container_width=True):
    st.session_state.explorer_range = (date(2024, 1, 1), date(2024, 12, 31))
if q2.button("☀️ Summer Week (Jun 10–16)", use_container_width=True):
    st.session_state.explorer_range = (date(2024, 6, 10), date(2024, 6, 16))
if q3.button("❄️ Winter Week (Jan 8–14)", use_container_width=True):
    st.session_state.explorer_range = (date(2024, 1, 8), date(2024, 1, 14))
if q4.button(f"🪔 Diwali Week ({diwali_date.strftime('%b %d')})", use_container_width=True):
    st.session_state.explorer_range = (date(2024, 10, 28), date(2024, 11, 3))

ctrl1, ctrl2 = st.columns([2, 1])
with ctrl1:
    selected_range = st.date_input(
        "Select 2024 Date Range",
        value=st.session_state.explorer_range,
        min_value=min_date,
        max_value=max_date,
        key="explorer_date_picker",
    )
with ctrl2:
    show_baseline = st.toggle("Show 24h Lag Baseline", value=True)

if isinstance(selected_range, tuple) and len(selected_range) == 2:
    start_d, end_d = selected_range
elif isinstance(selected_range, tuple) and len(selected_range) == 1:
    start_d = end_d = selected_range[0]
else:
    start_d = end_d = selected_range

if start_d > end_d:
    start_d, end_d = end_d, start_d

st.session_state.explorer_range = (start_d, end_d)

mask = (df["timestamp"].dt.date >= start_d) & (df["timestamp"].dt.date <= end_d)
window_df = df.loc[mask].copy()

if window_df.empty:
    st.warning("No test records match the selected date range.")
    st.stop()

win_m = compute_window_metrics(window_df)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Window RMSE", f"{win_m['rmse']:.2f} MW")
m2.metric("Window MAE", f"{win_m['mae']:.2f} MW")
m3.metric("Window MAPE", f"{win_m['mape']:.2f}%")
m4.metric("Baseline RMSE", f"{win_m['baseline_rmse']:.2f} MW")
m5.metric("Hours in Window", f"{len(window_df):,}")

chart_title = f"Electricity Demand: {start_d.strftime('%b %d, %Y')} → {end_d.strftime('%b %d, %Y')}"
st.plotly_chart(
    plot_forecast_series(window_df, show_baseline=show_baseline, title=chart_title),
    use_container_width=True,
)

with st.expander("View Hourly Data Table for Selected Window"):
    display_cols = ["timestamp", "actual", "predicted", "baseline", "error", "Temperature", "Humidity", "is_holiday"]
    st.dataframe(
        window_df[display_cols].rename(
            columns={
                "timestamp": "Timestamp",
                "actual": "Actual (MW)",
                "predicted": "Predicted (MW)",
                "baseline": "24h Lag Baseline (MW)",
                "error": "Error (Pred - Actual)",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
