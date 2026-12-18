"""Overview page: problem statement, KPI benchmarks, tech stack, and repo links."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import load_metrics, load_model
from utils.plotting import plot_benchmark_comparison

REPO_URL = "https://github.com/rohitgrewal/electricity-demand-forecasting"
NOTEBOOK_REL = "python machine learning model xgboost - electricity demand forecasting.ipynb"

st.title("⚡ Hourly Electricity Demand Forecasting")
st.markdown(
    "One-hour-ahead electricity load forecasting for India using **XGBoost (`XGBRegressor`)**, "
    "trained on five years of hourly weather, calendar, Indian holiday, and strictly causal demand-lag "
    "features (`2020–2024`). Built with a strict chronological split and leakage-free rolling windows "
    "to evaluate true out-of-sample generalization across all of `2024`."
)

try:
    metrics = load_metrics()
    _, model_source = load_model()
except Exception as exc:
    st.error(f"Could not load project artifacts: {exc}")
    st.stop()

xgb_m = metrics["test_metrics"]["xgboost"]
base_m = metrics["test_metrics"]["baseline_lag24"]
imp = metrics["test_metrics"]["improvement_pct"]
cv_m = metrics["cv_metrics"]
splits = metrics["splits"]
ds = metrics["dataset_stats"]

# KPI Cards
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(
    "XGBoost Test RMSE",
    f"{xgb_m['rmse']:.2f} MW",
    delta=f"-{imp['rmse_reduction_pct']:.1f}% vs baseline",
    delta_color="normal",
)
col2.metric(
    "XGBoost Test MAE",
    f"{xgb_m['mae']:.2f} MW",
    delta=f"-{imp['mae_reduction_pct']:.1f}% vs baseline",
    delta_color="normal",
)
col3.metric(
    "24h Lag Baseline RMSE",
    f"{base_m['rmse']:.2f} MW",
    delta=f"MAE {base_m['mae']:.2f} MW",
    delta_color="off",
)
col4.metric(
    "Test R² / MAPE",
    f"{xgb_m['r2']:.4f}",
    delta=f"MAPE {xgb_m['mape']:.2f}%",
    delta_color="off",
)
col5.metric(
    "5-Fold TimeSeries CV",
    f"{cv_m['mean_rmse']:.2f} MW",
    delta=f"± {cv_m['std_rmse']:.2f} RMSE",
    delta_color="off",
)

st.divider()

left, right = st.columns([1.25, 1.0], gap="large")

with left:
    st.plotly_chart(plot_benchmark_comparison(metrics), use_container_width=True)

with right:
    st.subheader("Project Snapshot")
    snapshot_df = pd.DataFrame(
        [
            {"Property": "Target Variable", "Value": "Hourly Demand (MW), 1h ahead"},
            {"Property": "Input Features", "Value": f"{len(metrics['features'])} features (calendar, holiday, weather, lags)"},
            {"Property": "Dataset Span", "Value": f"{ds['raw_rows']:,} raw → {ds['cleaned_rows']:,} cleaned hourly rows"},
            {"Property": "Train / Val / Test", "Value": f"{splits['train']['rows']:,} / {splits['validation']['rows']:,} / {splits['test']['rows']:,} rows"},
            {"Property": "Model Artifact", "Value": f"`{model_source}` (best iter {metrics['model_params']['best_iteration']})"},
        ]
    )
    st.dataframe(snapshot_df, hide_index=True, use_container_width=True)

    st.markdown("**Tech Stack**")
    badges = [
        "Python 3.12",
        "XGBoost 3.4",
        "scikit-learn",
        "pandas",
        "holidays (IN)",
        "Plotly",
        "Streamlit",
        "PyArrow / Parquet",
    ]
    st.markdown(
        "".join(f'<span class="tech-badge">{b}</span>' for b in badges),
        unsafe_allow_html=True,
    )

    st.markdown("")
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        st.link_button("🔗 GitHub Repository", REPO_URL, use_container_width=True)
    with btn_col2:
        st.link_button(
            "📓 Training Notebook",
            f"{REPO_URL}/blob/main/{NOTEBOOK_REL.replace(' ', '%20')}",
            use_container_width=True,
        )
    st.caption("Update the GitHub URL in `views/1_Overview.py` once pushed to your repository.")
