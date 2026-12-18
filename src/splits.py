"""Walk-forward (rolling-origin) splits.

Window k trains on everything before its cutoff and tests on the next `horizon` days.
The last window ends on the last day of data. No future data ever reaches training.
"""
import pandas as pd


def walk_forward_windows(df: pd.DataFrame, horizon: int, n_windows: int):
    """Yield (window_id, cutoff, train_df, test_df)."""
    last_day = df["ds"].max()
    for k in range(n_windows):
        # windows go back in time: the oldest window first
        steps_back = (n_windows - k) * horizon
        cutoff = last_day - pd.Timedelta(days=steps_back)
        test_end = cutoff + pd.Timedelta(days=horizon)
        train = df[df["ds"] <= cutoff]
        test = df[(df["ds"] > cutoff) & (df["ds"] <= test_end)]
        assert train["ds"].max() < test["ds"].min(), "leakage: train overlaps test"
        yield k, cutoff, train, test
