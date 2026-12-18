"""Pipeline & Leakage Controls page: visual workflow and chronological split verification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.data_loader import load_metrics
from utils.plotting import plot_chronological_splits

st.title("🛡️ Pipeline & Leakage Controls")
st.markdown(
    "Time-series models easily appear artificially accurate when future information leaks into "
    "imputation, rolling windows, or early stopping. This page documents every control enforcing "
    "strict causality from raw CSV to 2024 holdout evaluation."
)

try:
    metrics = load_metrics()
except Exception as exc:
    st.error(f"Could not load pipeline metadata: {exc}")
    st.stop()

splits = metrics["splits"]
cv_m = metrics["cv_metrics"]
ds = metrics["dataset_stats"]

# Visual Pipeline Diagram (clean responsive HTML cards)
st.subheader("End-to-End Causal Pipeline")
steps_html = """
<div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:0.75rem 0 1.25rem 0;">
  <div style="flex:1; min-width:140px; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:10px; padding:10px;">
    <div style="font-size:0.75rem; color:#64748B; font-weight:700;">1. RAW DATA</div>
    <div style="font-weight:700; color:#0F172A;">43,848 Hourly Rows</div>
    <div style="font-size:0.8rem; color:#475569;">2020–2024 CSV</div>
  </div>
  <div style="font-weight:700; color:#1D4ED8;">→</div>
  <div style="flex:1; min-width:150px; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:10px; padding:10px;">
    <div style="font-size:0.75rem; color:#64748B; font-weight:700;">2. HOURLY INDEX</div>
    <div style="font-weight:700; color:#0F172A;">DatetimeIndex + Calendar</div>
    <div style="font-size:0.8rem; color:#475569;">cumcount() 0..23</div>
  </div>
  <div style="font-weight:700; color:#1D4ED8;">→</div>
  <div style="flex:1; min-width:150px; background:#EFF6FF; border:1px solid #93C5FD; border-radius:10px; padding:10px;">
    <div style="font-size:0.75rem; color:#1D4ED8; font-weight:700;">3. CAUSAL IMPUTATION</div>
    <div style="font-weight:700; color:#0F172A;">Weather ffill + Mask</div>
    <div style="font-size:0.8rem; color:#475569;">No bfill / target drop</div>
  </div>
  <div style="font-weight:700; color:#1D4ED8;">→</div>
  <div style="flex:1; min-width:150px; background:#EFF6FF; border:1px solid #93C5FD; border-radius:10px; padding:10px;">
    <div style="font-size:0.75rem; color:#1D4ED8; font-weight:700;">4. FEATURES</div>
    <div style="font-weight:700; color:#0F172A;">holidays.IN + shift(1)</div>
    <div style="font-size:0.8rem; color:#475569;">15 causal predictors</div>
  </div>
  <div style="font-weight:700; color:#1D4ED8;">→</div>
  <div style="flex:1; min-width:150px; background:#F0FDFA; border:1px solid #5EEAD4; border-radius:10px; padding:10px;">
    <div style="font-size:0.75rem; color:#0F766E; font-weight:700;">5. CHRONO SPLIT</div>
    <div style="font-weight:700; color:#0F172A;">Train / Val / Test</div>
    <div style="font-size:0.8rem; color:#475569;">43,673 cleaned rows</div>
  </div>
  <div style="font-weight:700; color:#1D4ED8;">→</div>
  <div style="flex:1; min-width:150px; background:#FEF3C7; border:1px solid #FCD34D; border-radius:10px; padding:10px;">
    <div style="font-size:0.75rem; color:#B45309; font-weight:700;">6. MODEL & EVAL</div>
    <div style="font-weight:700; color:#0F172A;">XGBRegressor</div>
    <div style="font-size:0.8rem; color:#475569;">Early stop on 2023</div>
  </div>
</div>
"""
st.markdown(steps_html, unsafe_allow_html=True)

st.plotly_chart(plot_chronological_splits(splits), use_container_width=True)

st.divider()
st.subheader("Why This Pipeline Is Leakage-Free")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown(
        f"""
        1. **Shifted rolling windows (`Demand.shift(1)`):**
           `demand_rolling_mean_24hr` and `demand_rolling_std_24hr` are computed strictly over hours `t-24 .. t-1`. Without `shift(1)`, pandas `rolling(24)` includes the target hour `t` itself.
        2. **Continuous hourly alignment:**
           Instead of dropping the 4 completely empty rows on `2021-02-20` (which would offset row-based `shift(24)` and `shift(168)` by 4 hours), the pipeline reconstructs the full hourly grid first, computes lags, and only then removes the `{ds['raw_rows'] - ds['cleaned_rows']:,}` warmup/missing-target rows.
        3. **Causal weather imputation (`ffill`):**
           Missing `Temperature` (`{ds['missing_counts_raw']['Temperature']}`) and `Humidity` (`{ds['missing_counts_raw']['Humidity']}`) values use forward fill only—never backward fill (`bfill`), which would peek into future hours.
        """
    )
with c2:
    st.markdown(
        """
        4. **No imputed target evaluation:**
           Rows where raw `Demand` was `NaN` (`7` rows) are masked out before training and testing so metrics reflect only real observed demand.
        5. **Test set isolated from early stopping:**
           Early stopping (`early_stopping_rounds=50`) monitors `2023` (`8,760` rows), leaving `2024` (`8,783` rows) completely untouched until final evaluation.
        6. **Expanding-window `TimeSeriesSplit` CV:**
           Model stability across 2020–2023 is verified with 5 chronological folds rather than shuffled k-fold cross-validation.
        """
    )

st.divider()
st.subheader("5-Fold `TimeSeriesSplit` Cross-Validation (2020–2023)")
cv_df = pd.DataFrame(cv_m["folds"]).rename(
    columns={"fold": "Fold", "rmse": "RMSE (MW)", "mae": "MAE (MW)"}
)
st.dataframe(
    cv_df.style.format({"RMSE (MW)": "{:.2f}", "MAE (MW)": "{:.2f}"}),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    f"Mean CV RMSE: {cv_m['mean_rmse']:.2f} ± {cv_m['std_rmse']:.2f} MW | "
    f"Mean CV MAE: {cv_m['mean_mae']:.2f} ± {cv_m['std_mae']:.2f} MW"
)
