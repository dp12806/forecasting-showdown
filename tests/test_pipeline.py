"""Quick checks for the pipeline on small fake data (no downloads needed).

Run from the project folder:
    python -m tests.test_pipeline

Plain asserts, no pytest needed. Takes well under 2 minutes.
"""
import numpy as np
import yaml

from eval.metrics import bias, wmape
from run_all import run_windows, score_skus
from src.data import label_segments, make_synthetic
from src.hierarchy import build_hierarchy, reconcile, reconcile_mint_shrink
from src.models_classical import forecast_classical
from src.models_ml import forecast_lightgbm
from src.splits import walk_forward_windows

# Small settings so the tests run fast
N_SKUS, N_DAYS = 20, 250
HORIZON, N_WINDOWS, SEASON = 28, 2, 7


def small_data():
    """20 fake SKUs, 250 days, plus the hierarchy built from them."""
    df = make_synthetic(n_skus=N_SKUS, n_days=N_DAYS, seed=1)
    Y_df, S_df, tags, bottom_map, bottom_key = build_hierarchy(df)
    return df, Y_df, S_df, tags, bottom_map, bottom_key


def test_windows_do_not_leak(Y_df):
    """Training data must always end before the test period starts."""
    windows = list(walk_forward_windows(Y_df, HORIZON, N_WINDOWS))
    assert len(windows) == N_WINDOWS
    for k, cutoff, train, test in windows:
        assert train["ds"].max() < test["ds"].min(), f"window {k} leaks"
        assert train["ds"].max() == cutoff
        assert test["ds"].nunique() == HORIZON
    # The last window must end on the last day of data
    assert windows[-1][3]["ds"].max() == Y_df["ds"].max()
    print("OK  walk-forward windows never leak")


def test_metrics_on_tiny_example():
    """Hand-computed example.
    actual = [10, 0, 5], forecast = [12, 1, 5]
    errors = [2, 1, 0] -> sum|error| = 3, sum|actual| = 15
    WMAPE  = 3 / 15 = 0.2
    bias   = (12 + 1 + 5 - 15) / 15 = 3 / 15 = 0.2   (over-forecasting)
    """
    y_true, y_pred = [10, 0, 5], [12, 1, 5]
    assert abs(wmape(y_true, y_pred) - 0.2) < 1e-12
    assert abs(bias(y_true, y_pred) - 0.2) < 1e-12

    # Under-forecasting gives negative bias: (8 + 0 + 4 - 15) / 15 = -0.2
    assert abs(bias(y_true, [8, 0, 4]) - (-0.2)) < 1e-12
    # Perfect forecast
    assert wmape(y_true, y_true) == 0.0
    # All actuals zero -> undefined (NaN), not a crash
    assert np.isnan(wmape([0, 0], [1, 1]))
    print("OK  wmape and bias match the hand-computed example")


def test_reconciled_forecasts_are_coherent(Y_df, S_df, tags, bottom_key):
    """After reconciliation, SKU forecasts must add up to the Total forecast."""
    k, cutoff, train, test = next(walk_forward_windows(Y_df, HORIZON, 1))
    fc, _, fitted = forecast_classical(train, HORIZON, SEASON)
    fc_ml, _ = forecast_lightgbm(train, HORIZON)
    fc = fc.merge(fc_ml, on=["unique_id", "ds"], how="left")
    rec = reconcile(fc, S_df, tags, fitted_df=fitted)

    reconciled_cols = [c for c in rec.columns if "/" in c]
    # Every model gets BottomUp + MinTrace(OLS)
    assert "LightGBM/MinTrace_method-ols" in reconciled_cols
    assert "LightGBM/BottomUp" in reconciled_cols
    # The statsforecast models also get mint_shrink (unless it failed with a note)
    shrink_cols = [c for c in reconciled_cols if c.endswith("mint_shrink")]
    print(f"    mint_shrink columns: {shrink_cols}")
    assert len(shrink_cols) > 0, "mint_shrink failed for every model"

    sku_ids = tags[bottom_key]
    sku_sum = rec[rec["unique_id"].isin(sku_ids)].groupby("ds")[reconciled_cols].sum()
    total = rec[rec["unique_id"] == "Total"].set_index("ds")[reconciled_cols]
    for col in reconciled_cols:
        gap = (sku_sum[col] - total[col]).abs().max()
        assert gap < 1e-4 * max(1.0, total[col].abs().max()), f"{col} is not coherent (gap {gap})"
    print(f"OK  {len(reconciled_cols)} reconciled forecasts are coherent (SKUs sum to Total)")


def test_mint_shrink_falls_back(Y_df, S_df, tags):
    """If mint_shrink cannot run, it prints a note and returns None (no crash)."""
    k, cutoff, train, test = next(walk_forward_windows(Y_df, HORIZON, 1))
    fc, _, fitted = forecast_classical(train, HORIZON, SEASON)
    broken = fitted[fitted["unique_id"] != "Total"]  # fitted values missing for one series
    assert reconcile_mint_shrink(fc, broken, S_df, tags, "AutoETS") is None
    print("OK  mint_shrink failure falls back gracefully")


def test_pipeline_makes_leaderboard(df, Y_df, S_df, tags, bottom_map):
    """Classical + LightGBM end to end -> leaderboard with the expected columns."""
    cfg = yaml.safe_load(open("config.yaml"))
    segments = label_segments(df, cfg)
    fc_all, runtimes = run_windows(Y_df, S_df, tags, HORIZON, N_WINDOWS, SEASON)
    model_cols = [c for c in fc_all.columns if c not in ("unique_id", "ds", "window")]
    board = score_skus(fc_all, df, bottom_map, segments, model_cols)

    assert list(board.columns) == ["segment", "model", "n_series", "wmape", "bias"]
    assert "ALL" in set(board["segment"])
    for model in ["SeasonalNaive", "AutoETS", "CrostonOptimized", "TSB", "LightGBM"]:
        assert model in set(board["model"]), f"{model} missing from leaderboard"
        assert model in runtimes, f"{model} missing from runtimes"
    all_rows = board[board["segment"] == "ALL"]
    assert all_rows["n_series"].max() == N_SKUS
    assert all_rows["wmape"].notna().all()
    print(f"OK  pipeline produced a leaderboard with {len(board)} rows")


if __name__ == "__main__":
    df, Y_df, S_df, tags, bottom_map, bottom_key = small_data()
    test_windows_do_not_leak(Y_df)
    test_metrics_on_tiny_example()
    test_reconciled_forecasts_are_coherent(Y_df, S_df, tags, bottom_key)
    test_mint_shrink_falls_back(Y_df, S_df, tags)
    test_pipeline_makes_leaderboard(df, Y_df, S_df, tags, bottom_map)
    print("\nAll tests passed.")
