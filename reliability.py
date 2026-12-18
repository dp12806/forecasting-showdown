"""How reliable are the leaderboard numbers? Run after run_all.py:

    python reliability.py

Writes:
  results/reliability_windows.csv  WMAPE of each model in each of the 3 test windows
  results/reliability_gaps.csv     95% bootstrap interval for the WMAPE gap between two models

Bootstrap: draw 1500 products WITH replacement, recompute both WMAPEs, repeat 1000 times.
If the whole interval is below 0, model A is better than model B on this kind of product,
not just lucky with which products were in the sample.
(Approximate: it treats products as independent and ignores links between days.)
"""
import numpy as np
import pandas as pd
import yaml

from src.data import load_m5_subset

MODELS = ["SeasonalNaive", "AutoETS", "CrostonOptimized", "TSB", "LightGBM", "Chronos", "TimesFM"]
GAPS = [("ALL", "TimesFM", "AutoETS"), ("smooth", "TimesFM", "AutoETS"),
        ("smooth", "TimesFM", "LightGBM"), ("smooth", "LightGBM", "AutoETS"),
        ("smooth", "TimesFM", "Chronos")]


def wmape(g: pd.DataFrame, model: str) -> float:
    return (g[model] - g["y"]).abs().sum() / g["y"].sum()


def gap_interval(g: pd.DataFrame, a: str, b: str, n: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    per_product = (g.assign(err_a=(g[a] - g["y"]).abs(), err_b=(g[b] - g["y"]).abs())
                   .groupby("unique_id")[["err_a", "err_b", "y"]].sum().to_numpy())
    k = len(per_product)
    gaps = []
    for _ in range(n):
        s = per_product[rng.integers(0, k, k)].sum(axis=0)
        gaps.append(s[0] / s[2] - s[1] / s[2])
    return np.percentile(gaps, [2.5, 97.5])


def main():
    cfg = yaml.safe_load(open("config.yaml"))
    actual = load_m5_subset(cfg)[["unique_id", "ds", "y"]]
    segments = pd.read_csv("results/segments.csv")[["unique_id", "segment"]]
    fc = pd.read_parquet("results/forecasts.parquet")
    # Keep product-level rows only: "Total/CAT/DEPT/ITEM" -> "ITEM"
    fc = fc[fc["unique_id"].str.count("/") == 3].copy()
    fc["unique_id"] = fc["unique_id"].str.split("/").str[-1]
    d = (fc[["unique_id", "ds", "window"] + MODELS]
         .merge(actual, on=["unique_id", "ds"]).merge(segments, on="unique_id"))
    print(f"{d['unique_id'].nunique()} products, windows {sorted(d['window'].unique())}")

    rows = []
    for seg in ["ALL", "smooth", "intermittent"]:
        g = d if seg == "ALL" else d[d["segment"] == seg]
        for w, gw in g.groupby("window"):
            for m in MODELS:
                rows.append({"segment": seg, "window": int(w), "model": m, "wmape": wmape(gw, m)})
    windows = pd.DataFrame(rows)
    windows.to_csv("results/reliability_windows.csv", index=False)
    print(windows.pivot_table(index=["segment", "model"], columns="window", values="wmape").round(3))

    gap_rows = []
    for seg, a, b in GAPS:
        g = d if seg == "ALL" else d[d["segment"] == seg]
        lo, hi = gap_interval(g, a, b)
        gap_rows.append({"segment": seg, "model_a": a, "model_b": b,
                         "wmape_gap": wmape(g, a) - wmape(g, b), "ci_low": lo, "ci_high": hi})
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv("results/reliability_gaps.csv", index=False)
    print(gaps.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
