"""Zero-shot time-series foundation models (free, open weights).

Install (tested 2026-12-09 on a laptop CPU, no GPU needed for ~1,500 series):
    pip install chronos-forecasting==3.0.0 timesfm==3.0.2
A Colab T4 GPU is faster but optional.

Library APIs change between versions. If a call fails, check the model's GitHub README
and adjust the few lines inside the function. The rest of the pipeline stays the same.
"""
import time

import numpy as np
import pandas as pd


def _future_dates(train: pd.DataFrame, horizon: int) -> pd.DatetimeIndex:
    last = train["ds"].max()
    return pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")


def _to_frame(ids, preds, dates, name):
    rows = [pd.DataFrame({"unique_id": uid, "ds": dates, name: np.clip(p, 0, None)})
            for uid, p in zip(ids, preds)]
    return pd.concat(rows, ignore_index=True)


def forecast_chronos(train: pd.DataFrame, horizon: int,
                     model_name: str = "amazon/chronos-bolt-small", batch_size: int = 256):
    import torch
    from chronos import BaseChronosPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = BaseChronosPipeline.from_pretrained(model_name, device_map=device)
    groups = list(train.groupby("unique_id"))
    ids = [uid for uid, _ in groups]
    series = [torch.tensor(g["y"].to_numpy(), dtype=torch.float32) for _, g in groups]

    t0 = time.perf_counter()
    preds = []
    for i in range(0, len(series), batch_size):
        # chronos 3.x renamed the first argument "context" -> "inputs", so pass it by position
        q, _mean = pipe.predict_quantiles(series[i:i + batch_size],
                                          prediction_length=horizon, quantile_levels=[0.5])
        preds.extend(q[:, :, 0].cpu().numpy())
    runtime = {"Chronos": time.perf_counter() - t0}
    return _to_frame(ids, preds, _future_dates(train, horizon), "Chronos"), runtime


def forecast_timesfm(train: pd.DataFrame, horizon: int,
                     repo: str = "google/timesfm-2.5-200m-pytorch"):
    """TimesFM 2.5 (200M) zero-shot, written for the timesfm 3.x package.
    (The old 1.x classes TimesFm / TimesFmHparams no longer exist.)"""
    import timesfm

    # torch_compile=False: compiling needs a C++ compiler, which a Windows laptop usually lacks
    tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(repo, torch_compile=False)
    tfm.compile(timesfm.ForecastConfig(
        max_context=1024,          # use up to the last 1024 days of each series
        max_horizon=128,           # must be >= horizon (rounded to the model's patch size)
        normalize_inputs=True,     # scale each series so big and small sellers look alike
        per_core_batch_size=64,
        infer_is_positive=True,    # sales can't be negative
    ))
    groups = list(train.groupby("unique_id"))
    ids = [uid for uid, _ in groups]
    series = [g["y"].to_numpy(dtype=np.float32) for _, g in groups]

    t0 = time.perf_counter()
    point, _quantiles = tfm.forecast(horizon=horizon, inputs=series)
    runtime = {"TimesFM": time.perf_counter() - t0}
    preds = [p[:horizon] for p in point]
    return _to_frame(ids, preds, _future_dates(train, horizon), "TimesFM"), runtime
