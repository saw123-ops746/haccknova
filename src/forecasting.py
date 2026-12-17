"""Chronological trend forecasting with baseline comparison, MAE/RMSE, and uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


@dataclass
class ForecastResult:
    """Result container for fashion trend forecasting."""

    target_label: str
    metric_unit: str
    sufficient_data: bool
    reason: str
    history_df: pd.DataFrame
    validation_df: pd.DataFrame
    forecast_df: pd.DataFrame
    model_mae: float | None
    model_rmse: float | None
    baseline_mae: float | None
    baseline_rmse: float | None
    beats_baseline: bool | None
    data_notes: list[str]


def _compute_errors(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return round(mae, 3), round(rmse, 3)


def _build_design_matrix(df_series: pd.DataFrame) -> np.ndarray:
    """Build time-index + seasonal indicator matrix without future leakage."""
    t = df_series["time_idx"].to_numpy(dtype=np.float64).reshape(-1, 1)
    t_norm = t / max(1.0, float(t.max()) if len(t) else 1.0)
    seasons = df_series["season"].astype(str).tolist()
    season_cols = np.zeros((len(seasons), 4), dtype=np.float64)
    mapping = {"Spring": 0, "Summer": 1, "Fall": 2, "Winter": 3}
    for i, s in enumerate(seasons):
        if s in mapping:
            season_cols[i, mapping[s]] = 1.0
    return np.hstack([t_norm, season_cols])


def build_period_share_series(
    df: pd.DataFrame,
    dimension: str = "masterCategory",
    target_value: str = "Footwear",
) -> pd.DataFrame:
    """Aggregate chronological period share (%) and count for a category/colour."""
    if df.empty:
        return pd.DataFrame()
    periods = (
        df.groupby(["period_sort_key", "period", "year", "season"])
        .size()
        .rename("total_count")
        .reset_index()
        .sort_values("period_sort_key")
        .reset_index(drop=True)
    )
    if dimension == "ALL":
        periods["target_count"] = periods["total_count"]
    else:
        matched = (
            df[df[dimension].astype(str) == str(target_value)]
            .groupby("period")
            .size()
            .rename("target_count")
            .reset_index()
        )
        periods = periods.merge(matched, on="period", how="left")
        periods["target_count"] = periods["target_count"].fillna(0).astype(int)

    periods["share_pct"] = (periods["target_count"] / periods["total_count"].clip(lower=1) * 100.0).round(2)
    periods["time_idx"] = np.arange(len(periods), dtype=int)
    return periods


def run_chronological_forecast(
    df: pd.DataFrame,
    dimension: str = "masterCategory",
    target_value: str = "Footwear",
    metric_mode: str = "share_pct",
    horizon: int = 3,
    val_size: int = 3,
) -> ForecastResult:
    """Fit Ridge Seasonal-Trend model, compare to Naive/Seasonal baseline chronologically."""
    series = build_period_share_series(df, dimension=dimension, target_value=target_value)
    target_label = "Total Catalog" if dimension == "ALL" else f"{dimension}: {target_value}"
    unit = "Share (%)" if metric_mode == "share_pct" else "Product Count"
    data_notes: list[str] = []

    if series.empty or len(series) < 6:
        return ForecastResult(
            target_label=target_label,
            metric_unit=unit,
            sufficient_data=False,
            reason=(
                f"Insufficient chronological periods ({len(series)} found; need >= 6) "
                "to perform chronological train/validation split."
            ),
            history_df=series,
            validation_df=pd.DataFrame(),
            forecast_df=pd.DataFrame(),
            model_mae=None,
            model_rmse=None,
            baseline_mae=None,
            baseline_rmse=None,
            beats_baseline=None,
            data_notes=data_notes,
        )

    y_all = series[metric_mode].to_numpy(dtype=np.float64)
    non_zero_periods = int((series["target_count"] > 0).sum())
    if non_zero_periods < 4:
        return ForecastResult(
            target_label=target_label,
            metric_unit=unit,
            sufficient_data=False,
            reason=(
                f"Too sparse for reliable forecasting: '{target_label}' appears in only "
                f"{non_zero_periods} of {len(series)} historical periods."
            ),
            history_df=series,
            validation_df=pd.DataFrame(),
            forecast_df=pd.DataFrame(),
            model_mae=None,
            model_rmse=None,
            baseline_mae=None,
            baseline_rmse=None,
            beats_baseline=None,
            data_notes=data_notes,
        )

    years = sorted(series["year"].unique().tolist())
    missing_years = [y for y in range(min(years), max(years) + 1) if y not in years]
    if missing_years:
        data_notes.append(f"Irregular timeline: year(s) {missing_years} absent from dataset.")
    if int((series["total_count"] == 200).sum()) > 0 and metric_mode == "target_count":
        data_notes.append(
            "Warning: most historical periods are capped at n=200 sampled products; "
            "Share (%) is recommended over raw count."
        )

    val_n = min(max(2, int(val_size)), max(2, len(series) // 3))
    split_idx = len(series) - val_n
    train_df = series.iloc[:split_idx].copy()
    val_df = series.iloc[split_idx:].copy()

    # Scale t consistently from train max
    t_scale = max(1.0, float(train_df["time_idx"].max()))
    mapping = {"Spring": 0, "Summer": 1, "Fall": 2, "Winter": 3}

    def _featurize(sub_df: pd.DataFrame) -> np.ndarray:
        t_col = (sub_df["time_idx"].to_numpy(dtype=np.float64) / t_scale).reshape(-1, 1)
        s_cols = np.zeros((len(sub_df), 4), dtype=np.float64)
        for idx_row, sn in enumerate(sub_df["season"].astype(str).tolist()):
            if sn in mapping:
                s_cols[idx_row, mapping[sn]] = 1.0
        return np.hstack([t_col, s_cols])

    X_train = _featurize(train_df)
    y_train = train_df[metric_mode].to_numpy(dtype=np.float64)
    X_val = _featurize(val_df)
    y_val = val_df[metric_mode].to_numpy(dtype=np.float64)

    model = Ridge(alpha=1.5)
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)

    # Baseline: seasonal naive (same season last observed in train) else last observed value
    season_last = train_df.groupby("season")[metric_mode].last().to_dict()
    last_train_val = float(y_train[-1])
    baseline_pred = np.array(
        [float(season_last.get(sn, last_train_val)) for sn in val_df["season"].astype(str)],
        dtype=np.float64,
    )

    if metric_mode == "share_pct":
        val_pred = np.clip(val_pred, 0.0, 100.0)
        baseline_pred = np.clip(baseline_pred, 0.0, 100.0)
    else:
        val_pred = np.clip(val_pred, 0.0, None)
        baseline_pred = np.clip(baseline_pred, 0.0, None)

    model_mae, model_rmse = _compute_errors(y_val, val_pred)
    base_mae, base_rmse = _compute_errors(y_val, baseline_pred)

    val_out = val_df[["period", "year", "season", "total_count", metric_mode]].copy()
    val_out = val_out.rename(columns={metric_mode: "actual"})
    val_out["model_pred"] = np.round(val_pred, 2)
    val_out["baseline_pred"] = np.round(baseline_pred, 2)
    val_out["abs_error"] = np.round(np.abs(y_val - val_pred), 2)

    # Refit on full history to project forward horizon with empirical validation uncertainty
    X_full = _featurize(series)
    model_full = Ridge(alpha=1.5)
    model_full.fit(X_full, y_all)

    residuals = np.concatenate([y_all - model_full.predict(X_full), y_val - val_pred])
    sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 2 else float(model_rmse)
    sigma = max(sigma, 0.5)

    # Generate next chronological seasonal periods after last observed period
    last_year = int(series["year"].iloc[-1])
    last_season = str(series["season"].iloc[-1])
    season_cycle = ["Spring", "Summer", "Fall", "Winter"]
    cur_idx = season_cycle.index(last_season) if last_season in season_cycle else 3
    cur_year = last_year
    last_t = int(series["time_idx"].iloc[-1])

    future_rows = []
    for step in range(1, int(horizon) + 1):
        cur_idx = (cur_idx + 1) % 4
        if cur_idx == 0:
            cur_year += 1
        sn = season_cycle[cur_idx]
        future_rows.append(
            {
                "period": f"{cur_year}-{sn}",
                "year": cur_year,
                "season": sn,
                "time_idx": last_t + step,
            }
        )
    future_df = pd.DataFrame(future_rows)
    X_fut = _featurize(future_df)
    fut_pred = model_full.predict(X_fut)
    if metric_mode == "share_pct":
        fut_pred = np.clip(fut_pred, 0.0, 100.0)
    else:
        fut_pred = np.clip(fut_pred, 0.0, None)

    # Uncertainty widens with forecast horizon step
    step_scale = np.sqrt(np.arange(1, len(future_df) + 1, dtype=np.float64))
    z80 = 1.2816
    z95 = 1.9600
    future_df["forecast"] = np.round(fut_pred, 2)
    future_df["lower_80"] = np.round(
        np.clip(fut_pred - z80 * sigma * step_scale, 0.0, 100.0 if metric_mode == "share_pct" else None),
        2,
    )
    future_df["upper_80"] = np.round(
        np.clip(fut_pred + z80 * sigma * step_scale, 0.0, 100.0 if metric_mode == "share_pct" else None),
        2,
    )
    future_df["lower_95"] = np.round(
        np.clip(fut_pred - z95 * sigma * step_scale, 0.0, 100.0 if metric_mode == "share_pct" else None),
        2,
    )
    future_df["upper_95"] = np.round(
        np.clip(fut_pred + z95 * sigma * step_scale, 0.0, 100.0 if metric_mode == "share_pct" else None),
        2,
    )

    return ForecastResult(
        target_label=target_label,
        metric_unit=unit,
        sufficient_data=True,
        reason=(
            f"Evaluated Ridge (Seasonal + Trend) vs Seasonal Naive Baseline across "
            f"{len(train_df)} training periods and {len(val_df)} chronological holdout periods."
        ),
        history_df=series,
        validation_df=val_out,
        forecast_df=future_df,
        model_mae=model_mae,
        model_rmse=model_rmse,
        baseline_mae=base_mae,
        baseline_rmse=base_rmse,
        beats_baseline=bool(model_mae <= base_mae),
        data_notes=data_notes,
    )
