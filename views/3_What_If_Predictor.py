"""What-If Predictor page: interactive single-hour inference and sensitivity analysis."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import (
    FEATURES,
    compute_calendar_features,
    get_india_holidays_2024,
    load_model,
    load_test_predictions,
)
from utils.plotting import plot_temperature_sensitivity

st.title("🎛️ What-If Demand Predictor")
st.markdown(
    "Pick any hour from the **2024 test set** to auto-load all 15 features, then adjust weather, "
    "time, holiday status, or lag inputs to simulate demand changes live."
)

try:
    df = load_test_predictions()
    model, model_source = load_model()
    holidays_2024 = get_india_holidays_2024()
except Exception as exc:
    st.error(f"Could not initialize predictor: {exc}")
    st.stop()

st.warning(
    "⚠️ **Modeling caveat:** Manually overriding lag or rolling demand features independently of "
    "weather and calendar inputs can create physically unrealistic combinations (e.g., high yesterday "
    "demand paired with mismatched rolling averages).",
    icon="⚠️",
)

# Timestamp selection
sel_col1, sel_col2, sel_col3 = st.columns([1.2, 1.0, 1.0])
with sel_col1:
    selected_date = st.date_input(
        "Select 2024 Date",
        value=date(2024, 6, 15),
        min_value=date(2024, 1, 1),
        max_value=date(2024, 12, 31),
        key="whatif_date",
    )

day_rows = df[df["timestamp"].dt.date == selected_date].copy()
if day_rows.empty:
    st.error("No test rows found for that date.")
    st.stop()

available_hours = day_rows["hour"].astype(int).tolist()
with sel_col2:
    selected_hour = st.selectbox(
        "Select Base Hour (auto-fills features)",
        options=available_hours,
        index=min(14, len(available_hours) - 1),
        format_func=lambda h: f"{h:02d}:00",
        key="whatif_base_hour",
    )

base_row = day_rows[day_rows["hour"] == selected_hour].iloc[0]
base_ts = pd.Timestamp(base_row["timestamp"])
cal_info = compute_calendar_features(base_ts, holidays_2024)

# Reset widget state whenever the user selects a new base timestamp or clicks Reset
ts_key = base_ts.strftime("%Y-%m-%d %H:%M")
with sel_col3:
    st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
    reset_clicked = st.button("↺ Reset to Timestamp Values", use_container_width=True)

if st.session_state.get("whatif_loaded_ts") != ts_key or reset_clicked:
    st.session_state.whatif_loaded_ts = ts_key
    st.session_state.wi_temp = float(base_row["Temperature"])
    st.session_state.wi_hum = float(base_row["Humidity"])
    st.session_state.wi_hour = int(base_row["hour"])
    st.session_state.wi_holiday = bool(int(base_row["is_holiday"]))
    st.session_state.wi_lag24 = float(base_row["Demand_lag_24hr"])
    st.session_state.wi_lag168 = float(base_row["demand_lag_168hr"])
    st.session_state.wi_roll_mean = float(base_row["demand_rolling_mean_24hr"])
    st.session_state.wi_roll_std = float(base_row["demand_rolling_std_24hr"])

st.divider()

ctrl_left, ctrl_right = st.columns([1.05, 1.0], gap="large")

with ctrl_left:
    st.subheader("1. Adjust Inputs")
    w1, w2 = st.columns(2)
    with w1:
        temp_val = st.slider("Temperature (°C)", min_value=3.0, max_value=50.0, step=0.1, key="wi_temp")
        hour_val = st.slider("Hour of Day", min_value=0, max_value=23, step=1, key="wi_hour")
    with w2:
        hum_val = st.slider("Humidity (%)", min_value=20.0, max_value=95.0, step=0.5, key="wi_hum")
        holiday_val = st.toggle("Indian Public Holiday (`is_holiday`)", key="wi_holiday")

    st.markdown("**Historical Demand Inputs (MW)**")
    l1, l2 = st.columns(2)
    with l1:
        lag24_val = st.number_input("24h Lag (`Demand_lag_24hr`)", min_value=0.0, max_value=20000.0, step=50.0, key="wi_lag24")
        roll_mean_val = st.number_input("24h Rolling Mean (`demand_rolling_mean_24hr`)", min_value=0.0, max_value=20000.0, step=50.0, key="wi_roll_mean")
    with l2:
        lag168_val = st.number_input("168h Lag (`demand_lag_168hr`)", min_value=0.0, max_value=20000.0, step=50.0, key="wi_lag168")
        roll_std_val = st.number_input("24h Rolling Std (`demand_rolling_std_24hr`)", min_value=0.0, max_value=10000.0, step=10.0, key="wi_roll_std")

    # Recompute derived calendar features from selected date + adjusted hour
    effective_ts = pd.Timestamp(selected_date) + pd.Timedelta(hours=int(hour_val))
    eff_cal = compute_calendar_features(effective_ts, holidays_2024)

    input_record = {
        "hour": eff_cal["hour"],
        "dayofweek": eff_cal["dayofweek"],
        "month": eff_cal["month"],
        "year": eff_cal["year"],
        "dayofyear": eff_cal["dayofyear"],
        "Temperature": float(temp_val),
        "Humidity": float(hum_val),
        "weekofyear": eff_cal["weekofyear"],
        "quarter": eff_cal["quarter"],
        "is_weekend": eff_cal["is_weekend"],
        "is_holiday": int(holiday_val),
        "Demand_lag_24hr": float(lag24_val),
        "demand_lag_168hr": float(lag168_val),
        "demand_rolling_mean_24hr": float(roll_mean_val),
        "demand_rolling_std_24hr": float(roll_std_val),
    }

    with st.expander("Inspect All 15 Model Features"):
        feat_df = pd.DataFrame([input_record])[FEATURES].T.rename(columns={0: "Value"})
        st.dataframe(feat_df, use_container_width=True)
        st.caption(f"Calendar holiday on {effective_ts.strftime('%Y-%m-%d')}: {eff_cal['holiday_name']}")

with ctrl_right:
    st.subheader("2. Live Prediction Output")
    input_df = pd.DataFrame([input_record])[FEATURES]
    live_pred = float(model.predict(input_df)[0])
    stored_pred = float(base_row["predicted"])
    actual_val = float(base_row["actual"])
    delta_from_stored = live_pred - stored_pred

    is_unmodified = (
        abs(temp_val - float(base_row["Temperature"])) < 1e-6
        and abs(hum_val - float(base_row["Humidity"])) < 1e-6
        and int(hour_val) == int(base_row["hour"])
        and int(holiday_val) == int(base_row["is_holiday"])
        and abs(lag24_val - float(base_row["Demand_lag_24hr"])) < 1e-6
        and abs(lag168_val - float(base_row["demand_lag_168hr"])) < 1e-6
        and abs(roll_mean_val - float(base_row["demand_rolling_mean_24hr"])) < 1e-6
        and abs(roll_std_val - float(base_row["demand_rolling_std_24hr"])) < 1e-6
    )

    p1, p2 = st.columns(2)
    p1.metric(
        "Predicted Demand",
        f"{live_pred:,.2f} MW",
        delta=f"{delta_from_stored:+.2f} MW vs stored",
        delta_color="off",
    )
    if is_unmodified:
        p2.metric(
            "Actual Demand (2024)",
            f"{actual_val:,.2f} MW",
            delta=f"Err: {live_pred - actual_val:+.2f} MW",
            delta_color="off",
        )
        st.success(
            f"Unmodified timestamp `{ts_key}` — live prediction (`{live_pred:,.2f} MW`) matches stored "
            f"prediction (`{stored_pred:,.2f} MW`) via `{model_source}`."
        )
    else:
        p2.metric(
            "Original Stored Prediction",
            f"{stored_pred:,.2f} MW",
            delta=f"Actual was {actual_val:,.2f} MW",
            delta_color="off",
        )
        st.info("Inputs modified from base timestamp. Click **Reset to Timestamp Values** to compare directly with ground truth.")

    # Temperature sensitivity sweep
    temp_grid = np.linspace(3.0, 50.0, 48)
    sweep_df = pd.concat([input_df] * len(temp_grid), ignore_index=True)
    sweep_df["Temperature"] = temp_grid
    sweep_preds = model.predict(sweep_df[FEATURES])

    st.plotly_chart(
        plot_temperature_sensitivity(
            temps=temp_grid.tolist(),
            preds=sweep_preds.tolist(),
            current_temp=float(temp_val),
            current_pred=live_pred,
        ),
        use_container_width=True,
    )
