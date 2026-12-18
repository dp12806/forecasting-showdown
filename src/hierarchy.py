"""Build the product hierarchy and reconcile forecasts so levels add up.

Hierarchy: Total -> Category -> Department -> SKU
Every model forecasts every level; reconciliation then makes SKU forecasts
sum exactly to department, category and total forecasts.

Methods: BottomUp and MinTrace(OLS) for all models, plus MinTrace(mint_shrink)
for the statsforecast models (it needs in-sample fitted values).
"""
import pandas as pd
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, MinTrace
from hierarchicalforecast.utils import aggregate

SPEC = [
    ["total"],
    ["total", "cat_id"],
    ["total", "cat_id", "dept_id"],
    ["total", "cat_id", "dept_id", "item_id"],
]


def build_hierarchy(df: pd.DataFrame):
    """df: unique_id(=SKU), ds, y, cat_id, dept_id
    Returns Y_df (all levels), S_df, tags, and a map bottom_id -> SKU."""
    d = df.rename(columns={"unique_id": "item_id"}).copy()
    d["total"] = "Total"
    Y_df, S_df, tags = aggregate(d[["total", "cat_id", "dept_id", "item_id", "ds", "y"]], SPEC)
    bottom_key = "total/cat_id/dept_id/item_id"
    bottom_map = pd.DataFrame({"unique_id": tags[bottom_key]})
    bottom_map["sku"] = bottom_map["unique_id"].str.split("/").str[-1]
    return Y_df, S_df, tags, bottom_map, bottom_key


def reconcile(Y_hat_df: pd.DataFrame, S_df, tags: dict,
              fitted_df: pd.DataFrame = None) -> pd.DataFrame:
    """Reconcile base forecasts so every level adds up.

    1. BottomUp + MinTrace(OLS) for every model. They need no in-sample
       residuals, so they also work for LightGBM and the foundation models.
    2. MinTrace(mint_shrink) only for models that have in-sample fitted values
       in fitted_df (the statsforecast models). Skipped if fitted_df is None.
    """
    hrec = HierarchicalReconciliation(reconcilers=[BottomUp(), MinTrace(method="ols")])
    rec = hrec.reconcile(Y_hat_df=Y_hat_df, S_df=S_df, tags=tags)

    if fitted_df is None:
        return rec

    # One model at a time, so a failure only affects that one model
    model_cols = [c for c in fitted_df.columns if c not in ("unique_id", "ds", "y")]
    for model in model_cols:
        shrink = reconcile_mint_shrink(Y_hat_df, fitted_df, S_df, tags, model)
        if shrink is not None:
            rec = rec.merge(shrink, on=["unique_id", "ds"], how="left")
    return rec


def reconcile_mint_shrink(Y_hat_df: pd.DataFrame, fitted_df: pd.DataFrame, S_df,
                          tags: dict, model: str):
    """MinTrace(mint_shrink) for ONE model, using its in-sample fitted values.

    mint_shrink estimates the covariance of the in-sample errors (actual - fitted)
    across all series, shrunk towards its diagonal so it stays stable.
    Returns unique_id | ds | <model>/MinTrace_method-mint_shrink,
    or None if it fails (e.g. singular covariance), so the run can continue.
    """
    hrec = HierarchicalReconciliation(reconcilers=[MinTrace(method="mint_shrink")])
    try:
        out = hrec.reconcile(
            Y_hat_df=Y_hat_df[["unique_id", "ds", model]],
            Y_df=fitted_df[["unique_id", "ds", "y", model]],  # actuals + fitted values
            S_df=S_df,
            tags=tags,
        )
        new_col = f"{model}/MinTrace_method-mint_shrink"
        if out[new_col].isna().any():
            raise ValueError("result contains NaN")
    except Exception as e:
        print(f"  Note: mint_shrink failed for {model} ({e}). "
              f"Keeping only BottomUp + MinTrace(OLS) for it.")
        return None
    return out[["unique_id", "ds", new_col]]
