"""LightGBM global model with lag features (one model for all series)."""
import time

import lightgbm as lgb
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean


def forecast_lightgbm(train: pd.DataFrame, horizon: int):
    model = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=63,
        objective="tweedie",   # good default for count data with many zeros
        verbosity=-1, random_state=42,
    )
    mlf = MLForecast(
        models={"LightGBM": model},
        freq="D",
        lags=[7, 14, 28],
        lag_transforms={7: [RollingMean(window_size=7)], 28: [RollingMean(window_size=28)]},
        date_features=["dayofweek", "month"],
    )
    t0 = time.perf_counter()
    mlf.fit(train[["unique_id", "ds", "y"]])
    fc = mlf.predict(h=horizon)
    runtime = {"LightGBM": time.perf_counter() - t0}
    fc["LightGBM"] = fc["LightGBM"].clip(lower=0)
    return fc, runtime
