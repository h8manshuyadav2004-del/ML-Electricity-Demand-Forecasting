"""Model Insights page: feature importances, segmented errors, residuals, and best/worst days."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.data_loader import load_metrics, load_test_predictions
from utils.plotting import (
    plot_feature_importances,
    plot_mae_by_hour,
    plot_mae_by_month,
    plot_residual_histogram,
    plot_weekday_vs_weekend,
)

st.title("🔍 Model Insights & Error Analysis")
st.markdown(
    "Diagnostic breakdown of the **2024 test set (`8,783` hourly predictions)** — feature drivers, "
    "temporal error patterns, residual distribution, and extreme days."
)

try:
    df = load_test_predictions()
    metrics = load_metrics()
except Exception as exc:
    st.error(f"Could not load insights data: {exc}")
    st.stop()

importances = metrics["feature_importances"]
top3 = importances[:3]
top3_sum = sum(item["importance"] for item in top3) * 100.0
weather_sum = sum(
    item["importance"] for item in importances if item["feature"] in ("Temperature", "Humidity")
) * 100.0

# 1. Feature Importances
st.plotly_chart(plot_feature_importances(importances), use_container_width=True)
st.markdown(
    f"- **Weekly & daily autocorrelation dominate:** `{top3[0]['feature']}` ({top3[0]['importance']*100:.1f}%) and "
    f"`{top3[1]['feature']}` ({top3[1]['importance']*100:.1f}%) together account for "
    f"**{(top3[0]['importance'] + top3[1]['importance'])*100:.1f}%** of total gain share.\n"
    f"- **Top 3 features (`{top3[0]['feature']}`, `{top3[1]['feature']}`, `{top3[2]['feature']}`)** explain **{top3_sum:.1f}%** of splits.\n"
    f"- **Weather signals (`Temperature` + `Humidity`)** contribute **{weather_sum:.1f}%** combined importance, refining lag baselines during hot/cold swings."
)

st.divider()

# 2. MAE by Hour & Month
col_h, col_m = st.columns(2, gap="large")

hourly_mae = df.groupby("hour")["abs_error"].mean()
worst_hr = int(hourly_mae.idxmax())
best_hr = int(hourly_mae.idxmin())
daytime_mae = float(df[df["hour"].between(9, 20)]["abs_error"].mean())
overnight_mae = float(df[~df["hour"].between(9, 20)]["abs_error"].mean())

with col_h:
    st.plotly_chart(plot_mae_by_hour(df), use_container_width=True)
    st.markdown(
        f"- **Highest error hour:** `{worst_hr:02d}:00` averages **{hourly_mae.max():.1f} MW** MAE, while "
        f"`{best_hr:02d}:00` is the most predictable at **{hourly_mae.min():.1f} MW**.\n"
        f"- **Daytime vs. overnight:** Daytime hours (`09:00–20:00`) average **{daytime_mae:.1f} MW** MAE "
        f"compared to **{overnight_mae:.1f} MW** overnight."
    )

month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
monthly_mae = df.groupby("month")["abs_error"].mean()
worst_mo = int(monthly_mae.idxmax())
best_mo = int(monthly_mae.idxmin())

with col_m:
    st.plotly_chart(plot_mae_by_month(df), use_container_width=True)
    st.markdown(
        f"- **Seasonal spread:** **{month_names[worst_mo - 1]}** has the highest MAE (**{monthly_mae.max():.1f} MW**), "
        f"whereas **{month_names[best_mo - 1]}** is lowest (**{monthly_mae.min():.1f} MW**).\n"
        f"- **Peak-to-trough ratio:** Monthly MAE varies by **{(monthly_mae.max() / monthly_mae.min()):.2f}×** across 2024."
    )

st.divider()

# 3. Weekday vs Weekend & Residual Histogram
col_w, col_r = st.columns(2, gap="large")

wkday_mae = float(df[df["is_weekend"] == 0]["abs_error"].mean())
wkend_mae = float(df[df["is_weekend"] == 1]["abs_error"].mean())
wkday_rmse = float(np.sqrt((df[df["is_weekend"] == 0]["error"] ** 2).mean()))
wkend_rmse = float(np.sqrt((df[df["is_weekend"] == 1]["error"] ** 2).mean()))

with col_w:
    st.plotly_chart(plot_weekday_vs_weekend(df), use_container_width=True)
    diff_pct = (wkend_mae - wkday_mae) / wkday_mae * 100.0
    comp_word = "higher" if diff_pct > 0 else "lower"
    st.markdown(
        f"- **Calendar balance:** Weekend MAE (**{wkend_mae:.1f} MW**, RMSE {wkend_rmse:.1f} MW) is "
        f"**{abs(diff_pct):.1f}% {comp_word}** than weekday MAE (**{wkday_mae:.1f} MW**, RMSE {wkday_rmse:.1f} MW).\n"
        f"- **Strong regime separation:** Including `is_weekend` and `demand_lag_168hr` keeps error consistent across workdays and weekends."
    )

mean_err = float(df["error"].mean())
median_err = float(df["error"].median())
std_err = float(df["error"].std())
p05, p95 = np.percentile(df["error"], [5, 95])
within_200 = float((df["abs_error"] <= 200).mean() * 100.0)

with col_r:
    st.plotly_chart(plot_residual_histogram(df), use_container_width=True)
    st.markdown(
        f"- **Near-zero bias:** Mean residual is **{mean_err:+.1f} MW** (median **{median_err:+.1f} MW**, std **{std_err:.1f} MW**).\n"
        f"- **Error concentration:** **90%** of hourly errors fall between **{p05:+.1f} MW** and **{p95:+.1f} MW**, "
        f"and **{within_200:.1f}%** of hours are within ±200 MW."
    )

st.divider()

# 4. Best & Worst 10 Predicted Days
st.subheader("Best & Worst 10 Predicted Days in 2024")

df_daily = df.assign(date=df["timestamp"].dt.date).groupby("date", as_index=False).agg(
    mae=("abs_error", "mean"),
    rmse=("error", lambda s: float(np.sqrt(np.mean(s ** 2)))),
    mean_actual=("actual", "mean"),
    mean_pred=("predicted", "mean"),
    mean_temp=("Temperature", "mean"),
    is_holiday=("is_holiday", "max"),
    hours=("actual", "count"),
)

best_days = df_daily.nsmallest(10, "mae").copy()
worst_days = df_daily.nlargest(10, "mae").copy()

col_rename = {
    "date": "Date",
    "mae": "MAE (MW)",
    "rmse": "RMSE (MW)",
    "mean_actual": "Mean Actual",
    "mean_pred": "Mean Pred",
    "mean_temp": "Mean Temp (°C)",
    "is_holiday": "Holiday",
}

t1, t2 = st.columns(2, gap="large")
with t1:
    st.markdown("**Top 10 Most Accurate Days (Lowest Daily MAE)**")
    st.dataframe(
        best_days[["date", "mae", "rmse", "mean_actual", "mean_pred", "mean_temp", "is_holiday"]]
        .rename(columns=col_rename)
        .style.format({"MAE (MW)": "{:.1f}", "RMSE (MW)": "{:.1f}", "Mean Actual": "{:,.0f}", "Mean Pred": "{:,.0f}", "Mean Temp (°C)": "{:.1f}"}),
        hide_index=True,
        use_container_width=True,
    )
with t2:
    st.markdown("**Top 10 Hardest Days (Highest Daily MAE)**")
    st.dataframe(
        worst_days[["date", "mae", "rmse", "mean_actual", "mean_pred", "mean_temp", "is_holiday"]]
        .rename(columns=col_rename)
        .style.format({"MAE (MW)": "{:.1f}", "RMSE (MW)": "{:.1f}", "Mean Actual": "{:,.0f}", "Mean Pred": "{:,.0f}", "Mean Temp (°C)": "{:.1f}"}),
        hide_index=True,
        use_container_width=True,
    )

worst_day_row = worst_days.iloc[0]
best_day_row = best_days.iloc[0]
worst_holiday_count = int(worst_days["is_holiday"].sum())
st.markdown(
    f"- **Daily extremes:** Best day (`{best_day_row['date']}`) achieved **{best_day_row['mae']:.1f} MW** MAE, "
    f"while the hardest day (`{worst_day_row['date']}`) had **{worst_day_row['mae']:.1f} MW** MAE "
    f"(mean load **{worst_day_row['mean_actual']:,.0f} MW** at **{worst_day_row['mean_temp']:.1f}°C**).\n"
    f"- **Holiday overlap:** **{worst_holiday_count} of the 10** highest-error days coincide with public holidays, "
    f"reflecting sharp demand shifts on major festival days."
)
