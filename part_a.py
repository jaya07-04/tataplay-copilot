import os
import sqlite3
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load raw data
plans_raw = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))
subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)

def audit_df(df, name):
    missing_cnt = df.isna().sum()
    missing_pct = (df.isna().mean() * 100).round(2)
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": missing_cnt,
        "missing_pct": missing_pct,
    })
    print(f"=== AUDIT: {name} | shape={df.shape} ===")
    print(summary.to_string())
    print()

audit_df(subs_raw, "subscribers_raw")
audit_df(rech_raw, "recharges_raw")

# Exact audit checkpoints
sub_dups = int(subs_raw.duplicated().sum())
sub_distinct_ids = int(subs_raw["subscriber_id"].nunique(dropna=True))
age_num_raw = pd.to_numeric(subs_raw["age"], errors="coerce")
blank_age = int(subs_raw["age"].isna().sum())
outside_age = int(((age_num_raw.notna()) & ((age_num_raw < 10) | (age_num_raw > 100))).sum())
blank_pay = int(subs_raw["payment_mode"].isna().sum())
raw_city_spellings = int(subs_raw["city"].dropna().astype(str).nunique())
raw_auto_spellings = int(subs_raw["auto_renew"].dropna().astype(str).nunique())
blank_next_cycle = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

rech_dups = int(rech_raw.duplicated().sum())
rech_distinct_ids = int(rech_raw["recharge_id"].nunique(dropna=True))
amt_numeric_try = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
non_plain_amt = int(amt_numeric_try.isna().sum())
raw_status_spellings = int(rech_raw["status"].dropna().astype(str).nunique())
valid_sids = set(subs_raw["subscriber_id"].dropna().unique())
orphan_rech_rows = int((~rech_raw["subscriber_id"].isin(valid_sids)).sum())

print("--- Audit Checkpoints ---")
print({
    "sub_rows": len(subs_raw),
    "sub_dups": sub_dups,
    "sub_distinct_ids": sub_distinct_ids,
    "blank_age": blank_age,
    "outside_age_10_100": outside_age,
    "blank_payment_mode": blank_pay,
    "raw_city_spellings": raw_city_spellings,
    "raw_auto_spellings": raw_auto_spellings,
    "blank_next_cycle_recharge_inr": blank_next_cycle,
    "rech_rows": len(rech_raw),
    "rech_dups": rech_dups,
    "rech_distinct_ids": rech_distinct_ids,
    "non_plain_amount_inr": non_plain_amt,
    "raw_status_spellings": raw_status_spellings,
    "orphan_subscriber_rows": orphan_rech_rows,
})
print()

# 2. Clean subscribers (do NOT impute missing values!)
subs = subs_raw.drop_duplicates().copy()

city_map = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}
city_cleaned_series = subs["city"].astype(str).str.strip().str.lower().map(city_map)
city_changed_count = int((subs["city"].astype(str) != city_cleaned_series).sum())
subs["city"] = city_cleaned_series

auto_map = {
    "yes": "Yes", "y": "Yes",
    "no": "No", "n": "No",
}
auto_cleaned_series = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)
auto_changed_count = int((subs["auto_renew"].astype(str) != auto_cleaned_series).sum())
subs["auto_renew"] = auto_cleaned_series

age_clean = pd.to_numeric(subs["age"], errors="coerce")
invalid_age_mask = age_clean.notna() & ((age_clean < 10) | (age_clean > 100))
invalid_age_nulled = int(invalid_age_mask.sum())
age_clean.loc[invalid_age_mask] = pd.NA
subs["age"] = age_clean.astype("Int64")

for col in ["tenure_months", "add_on_count", "monthly_recharge_inr", "channels_watched", "support_calls_90d", "churned"]:
    subs[col] = pd.to_numeric(subs[col], errors="raise").astype("Int64")
for col in ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "next_cycle_recharge_inr"]:
    subs[col] = pd.to_numeric(subs[col], errors="coerce")

rem_missing_age = int(subs["age"].isna().sum())
rem_missing_pay = int(subs["payment_mode"].isna().sum())
churned_cnt = int((subs["churned"] == 1).sum())
churned_pct = round((subs["churned"] == 1).mean() * 100, 2)

print("--- Clean Subscribers Checkpoints ---")
print("City counts:", subs["city"].value_counts().to_dict())
print("Auto-renew counts:", subs["auto_renew"].value_counts().to_dict())
print({
    "clean_sub_rows": len(subs),
    "city_changed_count": city_changed_count,
    "auto_changed_count": auto_changed_count,
    "invalid_age_nulled": invalid_age_nulled,
    "remaining_missing_age": rem_missing_age,
    "remaining_missing_payment_mode": rem_missing_pay,
    "churned_count": churned_cnt,
    "churned_pct": churned_pct,
})
print()

# 3. Clean recharges
rech = rech_raw.drop_duplicates().copy()
after_dedup_rech = len(rech)
clean_sub_ids = set(subs["subscriber_id"].dropna().unique())
orphan_removed = int((~rech["subscriber_id"].isin(clean_sub_ids)).sum())
rech = rech[rech["subscriber_id"].isin(clean_sub_ids)].copy()

status_lower = rech["status"].astype(str).str.strip().str.lower()
status_changed = int((rech["status"].astype(str) != status_lower).sum())
rech["status"] = status_lower

monthly_lookup = subs.set_index("subscriber_id")["monthly_recharge_inr"]
amt_parsed = pd.to_numeric(rech["amount_inr"], errors="coerce")
rebuild_mask = amt_parsed.isna()
rebuilt_count = int(rebuild_mask.sum())
amt_parsed.loc[rebuild_mask] = rech.loc[rebuild_mask, "subscriber_id"].map(monthly_lookup).astype(float)
rech["amount_inr"] = amt_parsed.astype(float)

rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

succ_rech = rech[rech["status"] == "success"]
total_succ_inr = round(float(succ_rech["amount_inr"].sum()), 2)

print("--- Clean Recharges Checkpoints ---")
print("Status counts:", rech["status"].value_counts().to_dict())
print({
    "clean_rech_rows": len(rech),
    "dups_removed": len(rech_raw) - after_dedup_rech,
    "orphan_removed": orphan_removed,
    "status_changed": status_changed,
    "amounts_rebuilt": rebuilt_count,
    "total_successful_recharge_inr": total_succ_inr,
})
print()

# Save clean CSVs (plans copied unchanged)
subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
plans_raw.to_csv(os.path.join(CLEAN_DIR, "plans.csv"), index=False)

# 4. Write SQLite database and execute sql/queries.sql
db_path = os.path.join("data", "tataplay.db")
if os.path.exists(db_path):
    os.remove(db_path)

conn = sqlite3.connect(db_path)
subs.to_sql("subscribers", conn, index=False, if_exists="replace")
rech.to_sql("recharges", conn, index=False, if_exists="replace")
plans_raw.to_sql("plans", conn, index=False, if_exists="replace")

with open(os.path.join("sql", "queries.sql"), "r") as f:
    sql_script = f.read()

statements = [s.strip() for s in sql_script.split(";") if s.strip()]
q_names = ["Q1_revenue_by_plan", "Q2_never_recharged", "Q3_city_rankings", "Q4_tp00010_running_total"]

results = {}
for name, stmt in zip(q_names, statements):
    df_q = pd.read_sql_query(stmt, conn)
    results[name] = df_q
    print(f"=== {name} ({len(df_q)} rows) ===")
    print(df_q.to_string(index=False))
    print()

# Pandas groupby confirmation for Q1
q1_pd = (
    rech[rech["status"] == "success"]
    .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
    .merge(plans_raw[["plan_id", "plan_name"]], on="plan_id", how="inner")
    .groupby("plan_name", as_index=False)
    .agg(
        total_revenue=("amount_inr", "sum"),
        avg_recharge=("amount_inr", "mean"),
        distinct_subscribers=("subscriber_id", "nunique"),
    )
    .sort_values("total_revenue", ascending=False)
)
q1_pd["total_revenue"] = q1_pd["total_revenue"].round(2)
q1_pd["avg_recharge"] = q1_pd["avg_recharge"].round(2)
print("--- Q1 Pandas Groupby Confirmation ---")
print(q1_pd.to_string(index=False))
print()

# Q2 summary
q2_df = results["Q2_never_recharged"]
print("Q2 count:", len(q2_df), "| tenure_months == 0 count:", int((q2_df["tenure_months"] == 0).sum()))

# Q3 summary: count of RANK() == 1 per city + Kolkata first 4 rows
q3_df = results["Q3_city_rankings"]
rank1_per_city = q3_df[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count().to_dict()
print("Q3 RANK() == 1 per city:", rank1_per_city)
print("Q3 Kolkata first 4 rows:")
print(q3_df[q3_df["city"] == "Kolkata"].head(4).to_string(index=False))

conn.close()
