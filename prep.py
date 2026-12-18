"""Data and model preparation script for the Electricity Demand Forecasting app.

Reproduces the exact preprocessing pipeline from the notebook, exports the trained
XGBRegressor to portable JSON (`model.json`), generates 2024 test predictions in
`app_data/test_predictions.parquet`, and writes verified metrics/metadata to
`app_data/metrics.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import holidays
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "python machine learning model xgboost - electricity demand dataset.csv"
NOTEBOOK_PATH = ROOT / "python machine learning model xgboost - electricity demand forecasting.ipynb"
PKL_MODEL_PATH = ROOT / "electricity_demand_xgb_model.pkl"
JSON_MODEL_PATH = ROOT / "model.json"
APP_DATA_DIR = ROOT / "app_data"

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


def prepare_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Reproduce exact notebook preprocessing and return cleaned DataFrame + raw stats."""
    raw = pd.read_csv(csv_path)
    raw_stats = {
        "raw_rows": int(len(raw)),
        "raw_cols": int(raw.shape[1]),
        "missing_counts_raw": {k: int(v) for k, v in raw.isnull().sum().items()},
        "temperature_min": float(raw["Temperature"].min()),
        "temperature_max": float(raw["Temperature"].max()),
        "temperature_mean": float(raw["Temperature"].mean()),
        "humidity_min": float(raw["Humidity"].min()),
        "humidity_max": float(raw["Humidity"].max()),
        "humidity_mean": float(raw["Humidity"].mean()),
        "demand_min": float(raw["Demand"].min()),
        "demand_max": float(raw["Demand"].max()),
        "demand_mean": float(raw["Demand"].mean()),
        "demand_std": float(raw["Demand"].std()),
    }

    data = raw.copy()
    data["Timestamp"] = pd.to_datetime(data["Timestamp"], format="%d-%b-%y")
    data["hour"] = data.groupby("Timestamp").cumcount()
    data["Timestamp"] = data["Timestamp"] + pd.to_timedelta(data["hour"], unit="h")
    data = data.set_index("Timestamp").sort_index()

    # Exact calendar features derived from hourly DatetimeIndex
    data["hour"] = data.index.hour
    data["dayofweek"] = data.index.dayofweek
    data["month"] = data.index.month
    data["year"] = data.index.year
    data["dayofyear"] = data.index.dayofyear
    data["weekofyear"] = data.index.isocalendar().week.astype(int)
    data["quarter"] = data.index.quarter
    data["is_weekend"] = data.index.dayofweek.isin([5, 6]).astype(int)

    # Causal weather imputation
    data[["Temperature", "Humidity"]] = data[["Temperature", "Humidity"]].ffill()

    # Preserve contiguous index for lags without training/evaluating on imputed targets
    missing_demand_mask = data["Demand"].isna()
    demand_for_lags = data["Demand"].ffill()

    # Indian public holidays
    in_holidays = holidays.IN(years=sorted(data["year"].unique().tolist()))
    data["is_holiday"] = pd.Series(data.index.date, index=data.index).isin(in_holidays).astype(int)

    # Strictly causal lag and rolling features
    data["Demand_lag_24hr"] = demand_for_lags.shift(24)
    data["demand_lag_168hr"] = demand_for_lags.shift(168)
    data["demand_rolling_mean_24hr"] = demand_for_lags.shift(1).rolling(window=24).mean()
    data["demand_rolling_std_24hr"] = demand_for_lags.shift(1).rolling(window=24).std()

    data = data[~missing_demand_mask].dropna().copy()
    assert data.shape == (43673, 16), f"Expected (43673, 16), got {data.shape}"

    raw_stats["cleaned_rows"] = int(data.shape[0])
    raw_stats["cleaned_cols"] = int(data.shape[1])
    raw_stats["holiday_hours_cleaned"] = int(data["is_holiday"].sum())
    raw_stats["holidays_2024"] = {
        str(d): name for d, name in sorted(holidays.IN(years=[2024]).items())
    }
    return data, raw_stats


def extract_cv_results_from_notebook(nb_path: Path) -> list[dict]:
    """Read verified 5-fold TimeSeriesSplit CV outputs recorded in the notebook."""
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    folds = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "TimeSeriesSplit" in src and "cv_rmses" in src:
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    text = "".join(out.get("text", []))
                    for line in text.splitlines():
                        if line.startswith("Fold "):
                            # e.g. "Fold 1 -> RMSE: 233.75, MAE: 177.66"
                            parts = line.replace("->", ",").replace(":", ",").split(",")
                            fold_num = int(parts[0].strip().split()[1])
                            rmse_val = float(parts[2].strip())
                            mae_val = float(parts[4].strip())
                            folds.append({"fold": fold_num, "rmse": rmse_val, "mae": mae_val})
    return folds


def main() -> None:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    data, dataset_stats = prepare_dataset(RAW_CSV)

    train_tr = data.loc[:"2022-12-31 23:00:00"]
    val = data.loc["2023-01-01 00:00:00":"2023-12-31 23:00:00"]
    test = data.loc["2024-01-01 00:00:00":]

    X_test = test[FEATURES]
    y_test = test["Demand"]

    # Load pre-trained model without retraining
    model = joblib.load(PKL_MODEL_PATH)
    model.save_model(str(JSON_MODEL_PATH))

    # Verify portable JSON model produces identical predictions
    json_model = XGBRegressor()
    json_model.load_model(str(JSON_MODEL_PATH))

    preds_pkl = model.predict(X_test)
    preds_json = json_model.predict(X_test)
    assert np.allclose(preds_pkl, preds_json, atol=1e-4), "JSON model predictions diverge from PKL!"

    baseline = X_test["Demand_lag_24hr"]

    rmse_xgb = float(np.sqrt(mean_squared_error(y_test, preds_json)))
    mae_xgb = float(mean_absolute_error(y_test, preds_json))
    r2_xgb = float(r2_score(y_test, preds_json))
    mape_xgb = float(np.mean(np.abs((y_test - preds_json) / y_test)) * 100.0)

    rmse_base = float(np.sqrt(mean_squared_error(y_test, baseline)))
    mae_base = float(mean_absolute_error(y_test, baseline))
    r2_base = float(r2_score(y_test, baseline))
    mape_base = float(np.mean(np.abs((y_test - baseline) / y_test)) * 100.0)

    # Assert exact match against README metrics within rounding
    if round(rmse_xgb, 2) != 169.92 or round(mae_xgb, 2) != 120.24:
        raise RuntimeError(
            f"Metric mismatch vs README! Got RMSE={rmse_xgb:.4f}, MAE={mae_xgb:.4f}; "
            "expected RMSE=169.92, MAE=120.24"
        )
    if round(rmse_base, 2) != 399.28 or round(mae_base, 2) != 299.17:
        raise RuntimeError(
            f"Baseline mismatch vs README! Got RMSE={rmse_base:.4f}, MAE={mae_base:.4f}; "
            "expected RMSE=399.28, MAE=299.17"
        )

    # Save test predictions parquet
    out_df = pd.DataFrame(
        {
            "timestamp": test.index,
            "actual": y_test.values,
            "predicted": preds_json,
            "baseline": baseline.values,
            "error": preds_json - y_test.values,
            "abs_error": np.abs(y_test.values - preds_json),
        }
    )
    for col in FEATURES:
        out_df[col] = X_test[col].values

    parquet_path = APP_DATA_DIR / "test_predictions.parquet"
    out_df.to_parquet(parquet_path, index=False)

    cv_folds = extract_cv_results_from_notebook(NOTEBOOK_PATH)
    cv_rmses = [f["rmse"] for f in cv_folds]
    cv_maes = [f["mae"] for f in cv_folds]

    importances = [
        {"feature": feat, "importance": float(imp)}
        for feat, imp in zip(FEATURES, model.feature_importances_)
    ]
    importances.sort(key=lambda x: x["importance"], reverse=True)

    metrics_payload = {
        "features": FEATURES,
        "splits": {
            "train": {
                "start": str(train_tr.index.min()),
                "end": str(train_tr.index.max()),
                "rows": int(len(train_tr)),
            },
            "validation": {
                "start": str(val.index.min()),
                "end": str(val.index.max()),
                "rows": int(len(val)),
            },
            "test": {
                "start": str(test.index.min()),
                "end": str(test.index.max()),
                "rows": int(len(test)),
            },
        },
        "model_params": {
            "n_estimators": int(model.n_estimators),
            "early_stopping_rounds": int(model.early_stopping_rounds),
            "learning_rate": float(model.learning_rate),
            "max_depth": int(model.max_depth),
            "subsample": float(model.subsample),
            "colsample_bytree": float(model.colsample_bytree),
            "random_state": int(model.random_state),
            "objective": str(model.objective),
            "best_iteration": int(getattr(model, "best_iteration", 1499)),
        },
        "test_metrics": {
            "xgboost": {
                "rmse": rmse_xgb,
                "mae": mae_xgb,
                "r2": r2_xgb,
                "mape": mape_xgb,
            },
            "baseline_lag24": {
                "rmse": rmse_base,
                "mae": mae_base,
                "r2": r2_base,
                "mape": mape_base,
            },
            "improvement_pct": {
                "rmse_reduction_pct": float((rmse_base - rmse_xgb) / rmse_base * 100.0),
                "mae_reduction_pct": float((mae_base - mae_xgb) / mae_base * 100.0),
            },
        },
        "cv_metrics": {
            "n_splits": len(cv_folds),
            "folds": cv_folds,
            "mean_rmse": float(np.mean(cv_rmses)) if cv_rmses else None,
            "std_rmse": float(np.std(cv_rmses)) if cv_rmses else None,
            "mean_mae": float(np.mean(cv_maes)) if cv_maes else None,
            "std_mae": float(np.std(cv_maes)) if cv_maes else None,
        },
        "feature_importances": importances,
        "dataset_stats": dataset_stats,
    }

    metrics_path = APP_DATA_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Cleaned dataset verified: {data.shape}")
    print(f"Saved portable model:     {JSON_MODEL_PATH.name} ({JSON_MODEL_PATH.stat().st_size:,} bytes)")
    print(f"Saved test predictions:   {parquet_path} ({len(out_df):,} rows)")
    print(f"Saved metrics & metadata: {metrics_path}")
    print(f"XGBoost Test -> RMSE: {rmse_xgb:.2f}, MAE: {mae_xgb:.2f}, R2: {r2_xgb:.4f}, MAPE: {mape_xgb:.2f}%")
    print(f"Baseline     -> RMSE: {rmse_base:.2f}, MAE: {mae_base:.2f}")


if __name__ == "__main__":
    main()
