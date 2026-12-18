"""Run the whole Forecasting Showdown pipeline.

    python run_all.py --synthetic          # quick test on fake data (no download needed)
    python run_all.py                      # real M5 subset (put CSVs in data/raw/)
    python run_all.py --foundation         # also run Chronos + TimesFM (use Colab GPU)
    python run_all.py --agent              # also run the LLM selector agent (needs Ollama)
    python run_all.py --agent-only         # only the agent, on the saved results/ files (no retraining)

Outputs go to results/.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval.metrics import score_table  # noqa: E402
from src.data import label_segments, load_m5_subset, make_synthetic  # noqa: E402
from src.hierarchy import build_hierarchy, reconcile  # noqa: E402
from src.models_classical import forecast_classical  # noqa: E402
from src.models_ml import forecast_lightgbm  # noqa: E402
from src.splits import walk_forward_windows  # noqa: E402

RESULTS = Path("results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--foundation", action="store_true")
    ap.add_argument("--agent", action="store_true")
    ap.add_argument("--agent-only", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open("config.yaml"))
    if args.agent_only:
        run_agent_on_saved_results(cfg)
        return
    RESULTS.mkdir(exist_ok=True)
    h, n_win, season = cfg["eval"]["horizon"], cfg["eval"]["n_windows"], cfg["eval"]["season_length"]

    # 1. Data
    df = make_synthetic() if args.synthetic else load_m5_subset(cfg)
    segments = label_segments(df, cfg)
    segments.to_csv(RESULTS / "segments.csv", index=False)
    print("Segments:\n", segments["segment"].value_counts(), "\n")

    # 2. Hierarchy (Total -> Category -> Department -> SKU)
    Y_df, S_df, tags, bottom_map, bottom_key = build_hierarchy(df)

    # 3. Walk-forward evaluation (forecast + reconcile every window)
    use_foundation = args.foundation or cfg["models"]["run_foundation"]
    fc_all, runtimes = run_windows(Y_df, S_df, tags, h, n_win, season, use_foundation, cfg)
    fc_all.to_parquet(RESULTS / "forecasts.parquet")
    json.dump(runtimes, open(RESULTS / "runtimes.json", "w"), indent=2)

    # 4. Score at SKU level, by segment
    model_cols = [c for c in fc_all.columns if c not in ("unique_id", "ds", "window")]
    board = score_skus(fc_all, df, bottom_map, segments, model_cols)
    board.to_csv(RESULTS / "leaderboard.csv", index=False)

    # 5. Score per hierarchy level (does reconciliation help?)
    level_rows = []
    for level, ids in tags.items():
        part = fc_all[fc_all["unique_id"].isin(ids)]
        sc = score_table(part, Y_df, pd.DataFrame({"unique_id": ids, "segment": level}), model_cols)
        level_rows.append(sc[sc["segment"] != "ALL"])
    pd.concat(level_rows).to_csv(RESULTS / "by_level.csv", index=False)

    print("\nLeaderboard (SKU level, base models):")
    base = board[~board["model"].str.contains("/")]
    print(base.pivot(index="model", columns="segment", values="wmape").round(3))

    make_charts(board, runtimes)

    # 6. Optional: LLM selector agent
    if args.agent:
        run_agent(base, runtimes, cfg)

    print(f"\nDone. See {RESULTS}/")


def run_agent(base: pd.DataFrame, runtimes: dict, cfg: dict):
    """LLM selector agent: picks a model per segment, then compare with baselines."""
    from src.agent_selector import evaluate_picks, run_selector
    out = run_selector(base, runtimes, cfg["agent"]["ollama_model"])
    json.dump(out, open(RESULTS / "agent_output.json", "w"), indent=2)
    cmp = evaluate_picks(out.get("picks", {}), base)
    cmp.to_csv(RESULTS / "agent_vs_baselines.csv", index=False)
    print("\nAgent output:\n", json.dumps(out, indent=2))
    print("\nAgent vs. baselines:\n", cmp.to_string(index=False))


def run_agent_on_saved_results(cfg: dict):
    """Run only the agent, reading the leaderboard and runtimes saved by an earlier run."""
    board = pd.read_csv(RESULTS / "leaderboard.csv")
    runtimes = json.load(open(RESULTS / "runtimes.json"))
    base = board[~board["model"].str.contains("/")]   # base models only, no reconciliation
    run_agent(base, runtimes, cfg)


def run_windows(Y_df, S_df, tags, h, n_win, season, use_foundation=False, cfg=None):
    """Forecast every walk-forward window and reconcile it.
    Returns (all reconciled forecasts, average seconds per window per model)."""
    all_fc, runtimes = [], {}
    for k, cutoff, train, test in walk_forward_windows(Y_df, h, n_win):
        print(f"Window {k}: train until {cutoff.date()}")
        fc, rt, fitted = forecast_classical(train, h, season)
        fc_ml, rt_ml = forecast_lightgbm(train, h)
        fc = fc.merge(fc_ml, on=["unique_id", "ds"], how="left")
        rt.update(rt_ml)

        if use_foundation:
            from src.models_foundation import forecast_chronos, forecast_timesfm
            for fn, kw in [(forecast_chronos, {"model_name": cfg["models"]["chronos_model"]}),
                           (forecast_timesfm, {"repo": cfg["models"]["timesfm_repo"]})]:
                try:
                    f2, r2 = fn(train, h, **kw)
                    fc = fc.merge(f2, on=["unique_id", "ds"], how="left")
                    rt.update(r2)
                except Exception as e:  # keep going if one model's API changed
                    print(f"  {fn.__name__} failed: {e}")

        # BottomUp + MinTrace(OLS) for all models; mint_shrink for the
        # statsforecast models (the only ones with in-sample fitted values)
        rec = reconcile(fc, S_df, tags, fitted_df=fitted)
        rec["window"] = k
        all_fc.append(rec)
        for m, sec in rt.items():
            runtimes[m] = runtimes.get(m, 0) + sec / n_win

    return pd.concat(all_fc, ignore_index=True), runtimes


def score_skus(fc_all, df, bottom_map, segments, model_cols):
    """WMAPE + bias at SKU level, overall and per segment."""
    bottom = fc_all[fc_all["unique_id"].isin(bottom_map["unique_id"])]
    # Hierarchy ids look like "Total/HOBBIES/HOBBIES_1/ITEM_000" -> back to the SKU id
    bottom = bottom.merge(bottom_map, on="unique_id").drop(columns="unique_id")
    bottom = bottom.rename(columns={"sku": "unique_id"})
    actuals = df[["unique_id", "ds", "y"]]
    return score_table(bottom, actuals, segments, model_cols)


def make_charts(board: pd.DataFrame, runtimes: dict):
    base = board[~board["model"].str.contains("/")]

    # Chart 1: WMAPE by segment per model
    piv = base[base["segment"] != "ALL"].pivot(index="segment", columns="model", values="wmape")
    ax = piv.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("WMAPE (lower is better)")
    ax.set_title("Forecast error by product segment")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS / "wmape_by_segment.png", dpi=150)
    plt.close()

    # Chart 2: accuracy vs. compute
    overall = base[base["segment"] == "ALL"].set_index("model")["wmape"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, w in overall.items():
        if m in runtimes:
            ax.scatter(runtimes[m], w)
            ax.annotate(m, (runtimes[m], w), textcoords="offset points", xytext=(5, 5))
    ax.set_xscale("log")
    ax.set_xlabel("Seconds per window (log scale)")
    ax.set_ylabel("WMAPE (all SKUs)")
    ax.set_title("Accuracy vs. compute cost")
    plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_vs_cost.png", dpi=150)
    plt.close()

    # Chart 3: reconciliation effect (base vs MinTrace) on all SKUs
    allp = board[board["segment"] == "ALL"].copy()
    allp["base_model"] = allp["model"].str.split("/").str[0]
    allp["method"] = allp["model"].apply(lambda m: m.split("/")[1] if "/" in m else "Base")
    piv = allp.pivot(index="base_model", columns="method", values="wmape")
    ax = piv.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("WMAPE at SKU level")
    ax.set_title("Effect of hierarchical reconciliation")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS / "reconciliation_effect.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
