import numpy as np
import pandas as pd

SNAP_DATE = pd.Timestamp("2026-03-31")

NUMERIC_COLS = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def build_feature_table(subs_df: pd.DataFrame, rech_df: pd.DataFrame) -> pd.DataFrame:
    """Build subscriber-level feature table as of 2026-03-31 without imputing missing values."""
    s_df = subs_df.replace({None: np.nan}).copy()
    r_df = rech_df.replace({None: np.nan}).copy()
    r_df["recharge_dt"] = pd.to_datetime(r_df["recharge_date"])
    r_win = r_df[r_df["recharge_dt"] <= SNAP_DATE]

    succ = r_win[r_win["status"] == "success"]
    fail = r_win[r_win["status"] == "failed"]

    n_succ = succ.groupby("subscriber_id").size().rename("n_success_6m")
    n_fail = fail.groupby("subscriber_id").size().rename("n_failed_6m")
    last_dt = succ.groupby("subscriber_id")["recharge_dt"].max()
    recency = (SNAP_DATE - last_dt).dt.days.rename("recency_days")

    out = (
        s_df.merge(n_succ, on="subscriber_id", how="left")
        .merge(n_fail, on="subscriber_id", how="left")
        .merge(recency, on="subscriber_id", how="left")
    )
    out["n_success_6m"] = out["n_success_6m"].fillna(0).astype(int)
    out["n_failed_6m"] = out["n_failed_6m"].fillna(0).astype(int)
    out["recency_days"] = pd.to_numeric(out["recency_days"], errors="coerce")
    return out
