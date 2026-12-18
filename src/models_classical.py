"""Classical statistical baselines (fast, cheap, strong)."""
import time
import warnings

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import TSB, AutoETS, CrostonOptimized, SeasonalNaive

# statsforecast warns once per series that Croston fitted values are "expensive".
# We measured it: a few extra seconds, so we hide the warning to keep the log readable.
warnings.filterwarnings("ignore", message="Computing fitted values for CrostonOptimized")


def forecast_classical(train: pd.DataFrame, horizon: int, season_length: int):
    """Returns (forecast_df, runtime_seconds_per_model, fitted_df).

    fitted_df holds the in-sample (one-step-ahead) fitted values of every model
    on the training data: unique_id | ds | y | <model columns>.
    MinTrace(mint_shrink) reconciliation uses them to estimate how the errors of
    the different hierarchy levels move together.
    """
    models = [
        SeasonalNaive(season_length=season_length),
        AutoETS(season_length=season_length),
        CrostonOptimized(),               # made for intermittent demand
        TSB(alpha_d=0.2, alpha_p=0.2),    # Croston variant that handles obsolescence
    ]
    data = train[["unique_id", "ds", "y"]]
    fc, fitted, runtime = None, None, {}
    # Fit each model on its own so we can time each one separately
    # (fitting them together only gives one total time for all four).
    for model in models:
        sf = StatsForecast(models=[model], freq="D", n_jobs=-1)
        t0 = time.perf_counter()
        # fitted=True also stores in-sample fitted values (makes Croston a bit slower)
        fc_m = sf.forecast(df=data, h=horizon, fitted=True)
        runtime[str(model)] = time.perf_counter() - t0
        fit_m = sf.forecast_fitted_values()
        fc_m = fc_m.reset_index() if "unique_id" not in fc_m.columns else fc_m
        fit_m = fit_m.reset_index() if "unique_id" not in fit_m.columns else fit_m

        # Join this model's column onto the others
        fc = fc_m if fc is None else fc.merge(fc_m, on=["unique_id", "ds"])
        fitted = fit_m if fitted is None else fitted.merge(fit_m.drop(columns="y"),
                                                           on=["unique_id", "ds"])
    return fc, runtime, fitted
