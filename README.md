# Electricity Demand Forecasting (XGBoost)

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://ml-electricity-demand-forecasting.onrender.com/)

## Live Demo

- **Interactive Web App:** [Launch Live App on Render](https://ml-electricity-demand-forecasting.onrender.com/) *(free tier may take ~30–60s to wake up on first visit)*
- **Run locally:** `pip install -r requirements.txt && python prep.py && streamlit run app.py`

Hourly electricity demand forecasting pipeline built with Python and `XGBRegressor`. Given calendar indicators, Indian public holiday flags, weather measurements (`Temperature`, `Humidity`), and causal historical demand features, the model predicts electricity demand (in MW) one hour ahead.

> All exploratory analysis, leakage-free feature engineering, cross-validation, evaluation plots, and model serialization live in [`python machine learning model xgboost - electricity demand forecasting.ipynb`](python%20machine%20learning%20model%20xgboost%20-%20electricity%20demand%20forecasting.ipynb).

---

## 1. Dataset & Data Lineage

The dataset is committed directly in the repository at [`python machine learning model xgboost - electricity demand dataset.csv`](python%20machine%20learning%20model%20xgboost%20-%20electricity%20demand%20dataset.csv).

- **Coverage:** `2020-01-01 00:00` to `2024-12-31 23:00` (`43,848` hourly rows × `9` raw columns).
- **Raw columns:** `Timestamp`, `hour`, `dayofweek`, `month`, `year`, `dayofyear`, `Temperature`, `Humidity`, `Demand`.
- **Summary statistics (raw non-null values):**
  - `Temperature`: `3.00` to `50.00` (mean `25.07`, std `12.82`)
  - `Humidity`: `20.00` to `95.00` (mean `59.90`, std `18.34`)
  - `Demand`: `1,611.95` to `11,910.71` MW (mean `5,000.79`, std `1,412.53`)

### Preprocessing & Leakage Controls

1. **Hourly index reconstruction:** Raw `Timestamp` values store only the calendar date (`%d-%b-%y`). The notebook pairs each date with sequential hours (`0..23`) via `groupby('Timestamp').cumcount()` to build a continuous hourly `DatetimeIndex`, then derives `hour`, `dayofweek`, `month`, `year`, `dayofyear`, `weekofyear`, `quarter`, and `is_weekend` directly from the index (avoiding duplicate hours or alignment gaps from missing rows).
2. **Causal imputation:** Missing `Temperature` (7 rows) and `Humidity` (10 rows) are forward-filled (`ffill`) so no future weather values leak backward.
3. **Target integrity:** Rows with originally missing `Demand` (7 rows, including 4 consecutive missing hours on `2021-02-20`) are forward-filled solely to preserve contiguous lag indexing, then excluded via `~missing_demand_mask` so the model never trains or evaluates on imputed targets.
4. **Holiday encoding:** Indian public holidays are encoded as binary `is_holiday` (`2,136` holiday hours) using `holidays.IN`.
5. **Strictly causal lag & rolling features:**
   - `Demand_lag_24hr`: `Demand` shifted by 24 hours.
   - `demand_lag_168hr`: `Demand` shifted by 168 hours (7 days).
   - `demand_rolling_mean_24hr`: 24-hour rolling mean computed on `Demand.shift(1)` (excludes target hour `t`).
   - `demand_rolling_std_24hr`: 24-hour rolling standard deviation computed on `Demand.shift(1)` (excludes target hour `t`).
6. **Cleaned dataset:** Dropping the initial 168-hour warmup window and the 7 missing-target rows yields **`43,673` rows × `16` columns** (`15` features + `Demand`).

### Chronological Split Strategy

| Split | Date Range | Rows | Purpose |
| :--- | :--- | ---: | :--- |
| **Train (`X_tr`, `Y_tr`)** | `2020-01-08 00:00` – `2022-12-31 23:00` | 26,130 | Model fitting |
| **Validation (`X_val`, `Y_val`)** | `2023-01-01 00:00` – `2023-12-31 23:00` | 8,760 | Early stopping (`early_stopping_rounds=50`) |
| **Test (`X_test`, `Y_test`)** | `2024-01-01 00:00` – `2024-12-31 23:00` | 8,783 | Untouched holdout evaluation |

*(In addition, `X_train_full` / `Y_train_full` covering `2020–2023` is evaluated with 5-fold `TimeSeriesSplit` cross-validation.)*

---

## 2. Project Structure

```text
.
├── README.md
├── app.py                                                                      # Streamlit multipage app entry point
├── prep.py                                                                     # Reproducible data prep + model.json & app_data export
├── requirements.txt                                                            # Runtime dependencies for Streamlit Cloud
├── .streamlit/
│   └── config.toml                                                             # Light theme & headless server config
├── views/
│   ├── 1_Overview.py                                                           # KPI benchmarks, snapshot & tech stack
│   ├── 2_Forecast_Explorer.py                                                  # 2024 interactive Plotly explorer + date presets
│   ├── 3_What_If_Predictor.py                                                  # Live single-hour What-If simulator + temp sweep
│   ├── 4_Model_Insights.py                                                     # Feature importances, error slices & best/worst days
│   ├── 5_Pipeline_and_Leakage.py                                               # Causal pipeline diagram, splits & CV table
│   └── 6_Limitations_and_Next_Steps.py                                         # Caveats & production roadmap
├── utils/
│   ├── __init__.py
│   ├── data_loader.py                                                          # Cached model/data loaders & feature helpers
│   └── plotting.py                                                             # Responsive Plotly visualizations
├── app_data/
│   ├── metrics.json                                                            # Precomputed test, CV & dataset metadata
│   └── test_predictions.parquet                                                # 2024 holdout predictions + all 15 features
├── model.json                                                                  # Portable XGBoost model artifact
├── electricity_demand_xgb_model.pkl                                            # Trained XGBRegressor artifact (joblib)
├── python machine learning model xgboost - electricity demand forecasting.ipynb  # Exploratory + training & eval notebook
└── python machine learning model xgboost - electricity demand dataset.csv        # Hourly load & weather dataset (2020–2024)
```

---

## 3. Installation & Environment

Developed and verified on **Python 3.12.3** (CPU execution with `n_jobs=-1`; no GPU/CUDA required).

Create a virtual environment and install the exact packages used by the notebook:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install pandas==2.2.2 numpy==1.26.4 matplotlib==3.9.2 seaborn==0.13.2 `
            xgboost==3.4.1 scikit-learn==1.5.2 holidays==0.111 joblib==1.4.2 `
            nbformat==5.11.1 nbclient==0.11.0 ipykernel==7.4.0
```

---

## 4. Training & Reproducibility

All random operations in `XGBRegressor` are seeded with `random_state=42`.

You can run the full pipeline either interactively in VS Code / Jupyter or headlessly from the command line using `nbclient`:

```powershell
python -c "import nbformat; from nbclient import NotebookClient; p='python machine learning model xgboost - electricity demand forecasting.ipynb'; nb=nbformat.read(p, as_version=4); NotebookClient(nb, timeout=300, kernel_name='python3').execute(); nbformat.write(nb, p)"
```

**Final model hyperparameters (`XGBRegressor`):**
- `n_estimators=1500`, `early_stopping_rounds=50`, `learning_rate=0.01`
- `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`
- `objective='reg:squarederror'`, `random_state=42`, `n_jobs=-1`
- Stopped at `best_iteration = 1499` on the 2023 validation set and saved to `electricity_demand_xgb_model.pkl`.

---

## 5. Evaluation & Results

### 5-Fold `TimeSeriesSplit` Cross-Validation (`2020–2023`)

Evaluated with `XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42)`:

| Fold | RMSE (MW) | MAE (MW) |
| :--- | ---: | ---: |
| Fold 1 | 233.75 | 177.66 |
| Fold 2 | 147.77 | 114.33 |
| Fold 3 | 148.81 | 110.86 |
| Fold 4 | 151.30 | 111.13 |
| Fold 5 | 135.72 | 107.05 |
| **Mean ± Std** | **163.47 ± 35.55** | **124.20 ± 26.83** |

### Holdout Test Set (`2024`, 8,783 hourly rows)

| Model | RMSE (MW) | MAE (MW) |
| :--- | ---: | ---: |
| Persistence Baseline (`Demand_lag_24hr`) | 399.28 | 299.17 |
| **XGBoost (`model_xgb`)** | **169.92** | **120.24** |

The notebook also includes full-year `2024` actual-vs-predicted plots, a zoomed 14-day view (`2024-01-01` to `2024-01-14`), and a feature importance chart.

---

## 6. Inference

Load `electricity_demand_xgb_model.pkl` with `joblib` and pass a DataFrame containing the exact 15 feature columns in order:

```python
import joblib
import pandas as pd

model = joblib.load("electricity_demand_xgb_model.pkl")

features = [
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

sample = pd.DataFrame([{
    "hour": 0,
    "dayofweek": 0,
    "month": 1,
    "year": 2024,
    "dayofyear": 1,
    "Temperature": 3.0,
    "Humidity": 65.297046,
    "weekofyear": 1,
    "quarter": 1,
    "is_weekend": 0,
    "is_holiday": 0,
    "Demand_lag_24hr": 2373.967493,
    "demand_lag_168hr": 2752.0,
    "demand_rolling_mean_24hr": 2950.0,
    "demand_rolling_std_24hr": 650.0,
}])[features]

predicted_mw = model.predict(sample)[0]
print(f"Predicted demand: {predicted_mw:.2f} MW")
```

---

## 7. Limitations & Caveats

- **1-hour-ahead rolling dependency:** `demand_rolling_mean_24hr` and `demand_rolling_std_24hr` rely on `Demand.shift(1)` (demand from hour `t-1`). Multi-step horizons (e.g., 24h-ahead operational forecasting) require recursive prediction or removing sub-24h rolling features.
- **Contemporaneous weather inputs:** Inference expects `Temperature` and `Humidity` for the target hour `t`; in live deployment, these must come from weather forecasts rather than observed readings.
- **Dataset bounds & synthetic characteristics:** Raw `Temperature` is floored at `3.0` and capped at `50.0`, while `Humidity` is bounded to `[20.0, 95.0]`. Performance on real utility feeds outside these ranges or regions with different holiday calendars (`holidays.IN`) will require retraining.
- **Early-stopping ceiling:** Training reached `best_iteration = 1499` out of `n_estimators = 1500`, indicating slightly higher `n_estimators` or learning-rate tuning could further reduce validation error.
- **No license file:** This repository does not currently include a `LICENSE` file.

<!-- TODO: Add a LICENSE file (e.g., MIT) and a pinned requirements.txt if publishing publicly. -->
<!-- TODO: Document the original upstream source/provenance of `python machine learning model xgboost - electricity demand dataset.csv`. -->
<!-- TODO: Export the prediction and feature-importance charts from the notebook to an `assets/` folder and embed them in Section 1/5 if you want inline visuals in the README. -->
