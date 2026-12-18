"""Forecast accuracy metrics."""
import numpy as np
import pandas as pd


def wmape(y_true, y_pred) -> float:
    """Weighted MAPE = sum|error| / sum|actual|. Robust to zero days, unlike MAPE."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denom) if denom > 0 else np.nan


def bias(y_true, y_pred) -> float:
    """Positive = over-forecasting, negative = under-forecasting (as share of actuals)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true).sum()
    return float((y_pred - y_true).sum() / denom) if denom > 0 else np.nan


def score_table(forecasts: pd.DataFrame, actuals: pd.DataFrame, segments: pd.DataFrame,
                model_cols: list[str]) -> pd.DataFrame:
    """WMAPE + bias per model, overall and per segment.

    forecasts: unique_id, ds, window, <model columns>
    actuals:   unique_id, ds, y
    """
    merged = forecasts.merge(actuals[["unique_id", "ds", "y"]], on=["unique_id", "ds"])
    merged = merged.merge(segments[["unique_id", "segment"]], on="unique_id", how="left")

    rows = []
    for seg_name, part in [("ALL", merged)] + list(merged.groupby("segment")):
        for m in model_cols:
            if m not in part:
                continue
            p = part.dropna(subset=[m])
            rows.append({
                "segment": seg_name, "model": m, "n_series": p["unique_id"].nunique(),
                "wmape": wmape(p["y"], p[m]), "bias": bias(p["y"], p[m]),
            })
    return pd.DataFrame(rows)
