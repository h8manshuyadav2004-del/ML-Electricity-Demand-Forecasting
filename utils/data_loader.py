"""Cached data and model loading helpers for the Streamlit application."""

from __future__ import annotations

import json
from pathlib import Path

import holidays
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
MODEL_JSON_PATH = ROOT / "model.json"
MODEL_PKL_PATH = ROOT / "electricity_demand_xgb_model.pkl"
TEST_PARQUET_PATH = ROOT / "app_data" / "test_predictions.parquet"
METRICS_JSON_PATH = ROOT / "app_data" / "metrics.json"

FEATURES = [
    "hour",
    "dayofweek",
    "month",
    "year",
    "dayofyear",
    "Temperature",
    "Humidity",
    "weekofyear",
    "quarter",
    "is_weekend",
    "is_holiday",
    "Demand_lag_24hr",
    "demand_lag_168hr",
    "demand_rolling_mean_24hr",
    "demand_rolling_std_24hr",
]


@st.cache_resource(show_spinner="Loading XGBoost forecasting model...")
def load_model() -> tuple[XGBRegressor, str]:
    """Load the trained XGBRegressor from portable model.json, falling back to .pkl."""
    if MODEL_JSON_PATH.exists():
        try:
            model = XGBRegressor()
            model.load_model(str(MODEL_JSON_PATH))
            return model, "model.json"
        except Exception:
            pass
    if MODEL_PKL_PATH.exists():
        model = joblib.load(MODEL_PKL_PATH)
        return model, "electricity_demand_xgb_model.pkl"
    raise FileNotFoundError(
        "Neither model.json nor electricity_demand_xgb_model.pkl was found. Run `python prep.py` first."
    )


@st.cache_data(show_spinner="Loading 2024 test predictions...")
def load_test_predictions() -> pd.DataFrame:
    """Load precomputed 2024 test predictions and features."""
    if not TEST_PARQUET_PATH.exists():
        raise FileNotFoundError(
            "app_data/test_predictions.parquet was not found. Run `python prep.py` first."
        )
    df = pd.read_parquet(TEST_PARQUET_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    """Load precomputed metrics, splits, CV scores, and dataset metadata."""
    if not METRICS_JSON_PATH.exists():
        raise FileNotFoundError(
            "app_data/metrics.json was not found. Run `python prep.py` first."
        )
    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_india_holidays_2024() -> dict[str, str]:
    """Return mapping of YYYY-MM-DD -> Indian holiday name for 2024."""
    return {str(d): name for d, name in sorted(holidays.IN(years=[2024]).items())}


def compute_calendar_features(ts: pd.Timestamp, holidays_2024: dict[str, str]) -> dict:
    """Derive exact calendar and holiday features from a timestamp."""
    date_str = ts.strftime("%Y-%m-%d")
    return {
        "hour": int(ts.hour),
        "dayofweek": int(ts.dayofweek),
        "month": int(ts.month),
        "year": int(ts.year),
        "dayofyear": int(ts.dayofyear),
        "weekofyear": int(ts.isocalendar().week),
        "quarter": int(ts.quarter),
        "is_weekend": int(ts.dayofweek in (5, 6)),
        "is_holiday": int(date_str in holidays_2024),
        "holiday_name": holidays_2024.get(date_str, "None"),
    }


def compute_window_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE, and R2 for any slice of test_predictions."""
    actual = df["actual"].to_numpy()
    pred = df["predicted"].to_numpy()
    base = df["baseline"].to_numpy()

    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mae = float(np.mean(np.abs(actual - pred)))
    mape = float(np.mean(np.abs((actual - pred) / actual)) * 100.0)
    ss_res = float(np.sum((actual - pred) ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    base_rmse = float(np.sqrt(np.mean((actual - base) ** 2)))
    base_mae = float(np.mean(np.abs(actual - base)))
    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
        "baseline_rmse": base_rmse,
        "baseline_mae": base_mae,
    }
