"""Load the M5 data, take a small subset, and label each SKU with a segment.

Output: a long table with one row per (SKU, day):
    unique_id | ds | y | cat_id | dept_id
plus a segment table:
    unique_id | segment | zero_share | history_days
"""
from pathlib import Path

import numpy as np
import pandas as pd


def load_m5_subset(cfg: dict) -> pd.DataFrame:
    raw = Path(cfg["data"]["raw_dir"])
    sales = pd.read_csv(raw / "sales_train_evaluation.csv")
    calendar = pd.read_csv(raw / "calendar.csv")
    if "d" not in calendar.columns:
        # Some M5 copies (e.g. Nixtla's mirror) drop the "d" column. Row 1 is d_1
        # (2011-01-29), row 2 is d_2, ... so we can rebuild it from the row number.
        calendar["d"] = "d_" + (calendar.index + 1).astype(str)
    calendar = calendar[["d", "date"]]

    sales = sales[sales["store_id"] == cfg["data"]["store_id"]]
    sales = sales[sales["cat_id"].isin(cfg["data"]["categories"])]

    max_skus = cfg["data"].get("max_skus")
    if max_skus:
        # Sample reproducibly so results are the same every run
        sales = sales.sample(n=min(max_skus, len(sales)), random_state=42)

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    keep_days = day_cols[-cfg["data"]["last_n_days"]:]

    long = sales.melt(
        id_vars=["item_id", "dept_id", "cat_id"],
        value_vars=keep_days,
        var_name="d",
        value_name="y",
    )
    long = long.merge(calendar, on="d", how="left")
    long["ds"] = pd.to_datetime(long["date"])
    long = long.rename(columns={"item_id": "unique_id"})
    long = long[["unique_id", "ds", "y", "cat_id", "dept_id"]]
    return long.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def label_segments(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Smooth / intermittent / short-history label per SKU."""
    seg_cfg = cfg["segments"]
    last_day = df["ds"].max()

    rows = []
    for uid, g in df.groupby("unique_id"):
        sold = g.loc[g["y"] > 0, "ds"]
        first_sale = sold.min() if len(sold) else last_day
        history_days = (last_day - first_sale).days
        # Only count zeros after the first sale (before that the product didn't exist)
        active = g[g["ds"] >= first_sale]
        zero_share = float((active["y"] == 0).mean()) if len(active) else 1.0

        if history_days < seg_cfg["short_history_days"]:
            segment = "short_history"
        elif zero_share > seg_cfg["intermittent_zero_share"]:
            segment = "intermittent"
        else:
            segment = "smooth"
        rows.append((uid, segment, zero_share, history_days))

    return pd.DataFrame(rows, columns=["unique_id", "segment", "zero_share", "history_days"])


def make_synthetic(n_skus: int = 60, n_days: int = 400, seed: int = 0) -> pd.DataFrame:
    """Small fake dataset with the same columns, for testing the pipeline
    before you download M5. Run: python run_all.py --synthetic"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    frames = []
    for i in range(n_skus):
        cat = ["HOBBIES", "HOUSEHOLD"][i % 2]
        dept = f"{cat}_{1 + (i % 4) // 2}"
        base = rng.uniform(0.2, 6)
        weekly = 1 + 0.3 * np.sin(2 * np.pi * np.arange(n_days) / 7)
        y = rng.poisson(base * weekly)
        if i % 5 == 0:  # some products launch late
            y[: rng.integers(n_days - 150, n_days - 60)] = 0
        frames.append(pd.DataFrame({
            "unique_id": f"ITEM_{i:03d}", "ds": dates, "y": y.astype(float),
            "cat_id": cat, "dept_id": dept,
        }))
    return pd.concat(frames, ignore_index=True)
