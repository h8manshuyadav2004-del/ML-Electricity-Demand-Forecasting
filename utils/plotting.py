"""Reusable Plotly chart builders for the Electricity Demand Forecasting app."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CHART_FONT = dict(family="Inter, Segoe UI, sans-serif", size=12, color="#0F172A")
BASE_LAYOUT = dict(
    template="plotly_white",
    font=CHART_FONT,
    margin=dict(l=20, r=20, t=48, b=24),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
)


def plot_benchmark_comparison(metrics: dict) -> go.Figure:
    """Grouped bar chart comparing 24h persistence baseline vs XGBoost on 2024 test set."""
    xgb = metrics["test_metrics"]["xgboost"]
    base = metrics["test_metrics"]["baseline_lag24"]

    fig = go.Figure(
        data=[
            go.Bar(
                name="24h Lag Baseline",
                x=["RMSE (MW)", "MAE (MW)"],
                y=[base["rmse"], base["mae"]],
                marker_color="#94A3B8",
                text=[f"{base['rmse']:.2f}", f"{base['mae']:.2f}"],
                textposition="outside",
            ),
            go.Bar(
                name="XGBoost",
                x=["RMSE (MW)", "MAE (MW)"],
                y=[xgb["rmse"], xgb["mae"]],
                marker_color="#1D4ED8",
                text=[f"{xgb['rmse']:.2f}", f"{xgb['mae']:.2f}"],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="2024 Test Error: XGBoost vs. 24h Persistence Baseline",
        barmode="group",
        yaxis_title="Error (MW)",
        height=340,
    )
    fig.update_yaxes(range=[0, max(base["rmse"], base["mae"]) * 1.18])
    return fig


def plot_forecast_series(df: pd.DataFrame, show_baseline: bool = True, title: str = "Actual vs. Predicted Demand (MW)") -> go.Figure:
    """Interactive time-series chart with Plotly range slider."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["actual"],
            name="Actual Demand",
            line=dict(color="#0F172A", width=2),
            hovertemplate="%{y:,.1f} MW<extra>Actual</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["predicted"],
            name="XGBoost Predicted",
            line=dict(color="#1D4ED8", width=2, dash="dot"),
            hovertemplate="%{y:,.1f} MW<extra>XGBoost</extra>",
        )
    )
    if show_baseline:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["baseline"],
                name="24h Lag Baseline",
                line=dict(color="#94A3B8", width=1.4),
                opacity=0.7,
                hovertemplate="%{y:,.1f} MW<extra>Baseline</extra>",
            )
        )

    fig.update_layout(
        **BASE_LAYOUT,
        title=title,
        xaxis_title="Timestamp",
        yaxis_title="Electricity Demand (MW)",
        height=470,
    )
    fig.update_xaxes(rangeslider_visible=True)
    return fig


def plot_temperature_sensitivity(temps: list[float], preds: list[float], current_temp: float, current_pred: float) -> go.Figure:
    """Line chart showing predicted demand sensitivity across Temperature 3..50 C."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=temps,
            y=preds,
            mode="lines",
            name="Predicted Demand",
            line=dict(color="#1D4ED8", width=2.5),
            hovertemplate="Temp %{x:.1f}°C → %{y:,.1f} MW<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_temp],
            y=[current_pred],
            mode="markers",
            name="Selected Point",
            marker=dict(color="#DC2626", size=11, line=dict(color="#FFFFFF", width=2)),
            hovertemplate="Current: %{x:.1f}°C → %{y:,.1f} MW<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="Temperature Sensitivity Sweep (Other Inputs Held Fixed)",
        xaxis_title="Temperature (°C)",
        yaxis_title="Predicted Demand (MW)",
        height=320,
    )
    return fig


def plot_feature_importances(importances: list[dict]) -> go.Figure:
    """Horizontal bar chart of XGBoost feature importances."""
    imp_df = pd.DataFrame(importances).sort_values("importance", ascending=True)
    fig = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        text=imp_df["importance"].map(lambda v: f"{v * 100:.1f}%"),
        color="importance",
        color_continuous_scale=["#93C5FD", "#1D4ED8"],
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="XGBoost Feature Importances (Gain Share)",
        xaxis_title="Relative Importance",
        yaxis_title="",
        coloraxis_showscale=False,
        height=460,
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(range=[0, imp_df["importance"].max() * 1.18])
    return fig


def plot_mae_by_hour(df: pd.DataFrame) -> go.Figure:
    """Bar chart of Mean Absolute Error by hour of day (0..23)."""
    hourly = df.groupby("hour", as_index=False)["abs_error"].mean()
    fig = px.bar(
        hourly,
        x="hour",
        y="abs_error",
        text=hourly["abs_error"].map(lambda v: f"{v:.0f}"),
        color="abs_error",
        color_continuous_scale=["#DBEAFE", "#1E40AF"],
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="Mean Absolute Error by Hour of Day (2024)",
        xaxis_title="Hour of Day (0–23)",
        yaxis_title="MAE (MW)",
        coloraxis_showscale=False,
        height=360,
    )
    fig.update_xaxes(dtick=2)
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, hourly["abs_error"].max() * 1.18])
    return fig


def plot_mae_by_month(df: pd.DataFrame) -> go.Figure:
    """Bar chart of Mean Absolute Error by month."""
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = df.groupby("month", as_index=False)["abs_error"].mean().sort_values("month")
    monthly["month_name"] = monthly["month"].map(lambda m: month_names[int(m) - 1])
    fig = px.bar(
        monthly,
        x="month_name",
        y="abs_error",
        text=monthly["abs_error"].map(lambda v: f"{v:.0f}"),
        color="abs_error",
        color_continuous_scale=["#CCFBF1", "#0F766E"],
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="Mean Absolute Error by Month (2024)",
        xaxis_title="Month",
        yaxis_title="MAE (MW)",
        coloraxis_showscale=False,
        height=360,
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, monthly["abs_error"].max() * 1.18])
    return fig


def plot_weekday_vs_weekend(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Weekday vs Weekend MAE and RMSE."""
    rows = []
    for flag, label in [(0, "Weekday"), (1, "Weekend")]:
        sub = df[df["is_weekend"] == flag]
        mae = float(sub["abs_error"].mean())
        rmse = float((sub["error"] ** 2).mean() ** 0.5)
        rows.append({"Segment": label, "Metric": "MAE", "MW": mae})
        rows.append({"Segment": label, "Metric": "RMSE", "MW": rmse})
    seg_df = pd.DataFrame(rows)
    fig = px.bar(
        seg_df,
        x="Segment",
        y="MW",
        color="Metric",
        barmode="group",
        text=seg_df["MW"].map(lambda v: f"{v:.1f}"),
        color_discrete_map={"MAE": "#0D9488", "RMSE": "#1D4ED8"},
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="Weekday vs. Weekend Error (2024)",
        xaxis_title="",
        yaxis_title="Error (MW)",
        height=360,
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, seg_df["MW"].max() * 1.18])
    return fig


def plot_residual_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of prediction residuals (Predicted - Actual)."""
    fig = px.histogram(
        df,
        x="error",
        nbins=60,
        color_discrete_sequence=["#1D4ED8"],
        opacity=0.85,
    )
    mean_err = float(df["error"].mean())
    fig.add_vline(x=0, line_dash="solid", line_color="#0F172A", line_width=1.5)
    fig.add_vline(
        x=mean_err,
        line_dash="dash",
        line_color="#DC2626",
        line_width=1.5,
        annotation_text=f"Mean: {mean_err:+.1f} MW",
        annotation_position="top right",
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title="Residual Distribution (Predicted − Actual, MW)",
        xaxis_title="Prediction Error (MW)",
        yaxis_title="Hourly Count",
        height=360,
    )
    return fig


def plot_chronological_splits(splits: dict) -> go.Figure:
    """Timeline bar chart illustrating strictly chronological Train / Validation / Test splits."""
    rows = [
        dict(
            Split="Train (2020–2022)",
            Start=splits["train"]["start"],
            End=splits["train"]["end"],
            Rows=f"{splits['train']['rows']:,} hrs",
            Color="#1D4ED8",
        ),
        dict(
            Split="Validation (2023)",
            Start=splits["validation"]["start"],
            End=splits["validation"]["end"],
            Rows=f"{splits['validation']['rows']:,} hrs",
            Color="#0D9488",
        ),
        dict(
            Split="Holdout Test (2024)",
            Start=splits["test"]["start"],
            End=splits["test"]["end"],
            Rows=f"{splits['test']['rows']:,} hrs",
            Color="#F59E0B",
        ),
    ]
    df_tl = pd.DataFrame(rows)
    fig = px.timeline(
        df_tl,
        x_start="Start",
        x_end="End",
        y="Split",
        color="Split",
        text="Rows",
        color_discrete_map={r["Split"]: r["Color"] for r in rows},
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        **BASE_LAYOUT,
        title="Chronological Split Timeline (Zero Future Leakage)",
        xaxis_title="Date",
        yaxis_title="",
        showlegend=False,
        height=260,
    )
    fig.update_traces(textposition="inside")
    return fig
