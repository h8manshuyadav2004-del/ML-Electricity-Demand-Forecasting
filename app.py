"""Entry point for the Electricity Demand Forecasting Streamlit application."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Electricity Demand Forecasting | XGBoost",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal styling for crisp cards and mobile readability
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .tech-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
        font-size: 0.82rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

pages = [
    st.Page("views/1_Overview.py", title="Overview", icon="🏠", default=True),
    st.Page("views/2_Forecast_Explorer.py", title="Forecast Explorer", icon="📈"),
    st.Page("views/3_What_If_Predictor.py", title="What-If Predictor", icon="🎛️"),
    st.Page("views/4_Model_Insights.py", title="Model Insights", icon="🔍"),
    st.Page("views/5_Pipeline_and_Leakage.py", title="Pipeline & Leakage Controls", icon="🛡️"),
    st.Page("views/6_Limitations_and_Next_Steps.py", title="Limitations & Next Steps", icon="🧭"),
]

with st.sidebar:
    st.markdown("### ⚡ Demand Forecast ML")
    st.caption("1-Hour-Ahead Indian Electricity Load Forecasting with `XGBRegressor`")
    st.divider()

pg = st.navigation(pages)
pg.run()

with st.sidebar:
    st.divider()
    st.caption("Data: 2020–2024 Hourly (43,673 rows)")
    st.caption("Test Holdout: Full Year 2024 (8,783 hrs)")
