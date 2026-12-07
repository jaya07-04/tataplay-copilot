import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))
test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))

# Rebuild 6-month recharge features as of 2026-03-31 so we can match Part B's exact feature pipeline
SNAP_DATE = pd.Timestamp("2026-03-31")
rech["recharge_dt"] = pd.to_datetime(rech["recharge_date"])
rech_win = rech[rech["recharge_dt"] <= SNAP_DATE].copy()
succ_df = rech_win[rech_win["status"] == "success"]
fail_df = rech_win[rech_win["status"] == "failed"]

n_success_6m = succ_df.groupby("subscriber_id").size().rename("n_success_6m")
n_failed_6m = fail_df.groupby("subscriber_id").size().rename("n_failed_6m")
last_succ_dt = succ_df.groupby("subscriber_id")["recharge_dt"].max()
recency_days = ((SNAP_DATE - last_succ_dt).dt.days).rename("recency_days")

df = (
    subs.merge(n_success_6m, on="subscriber_id", how="left")
    .merge(n_failed_6m, on="subscriber_id", how="left")
    .merge(recency_days, on="subscriber_id", how="left")
)
df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)

# 1. K-Means (K = 2..8) on tenure_months, hours_watched_per_week, monthly_recharge_inr
km_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler_km = StandardScaler()
X_km = scaler_km.fit_transform(df[km_cols])

from sklearn.metrics import silhouette_score

print("=== PART C.1: K-MEANS SWEEP (K=2..8) ===")
print(f"{'K':>2} | {'inertia':>10} | {'silhouette':>10}")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_km)
    sil = silhouette_score(X_km, labels)
    print(f"{k:2d} | {km.inertia_:10.1f} | {sil:10.3f}")
print()

# Choose K = 4 (clear elbow, strong business separation into distinct subscriber archetypes)
CHOSEN_K = 4
km_final = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=42)
df["cluster_raw"] = km_final.fit_predict(X_km)

# Name clusters based on profile: highest mean monthly_recharge_inr -> "Premium", highest churn -> "At-Risk"
prof = df.groupby("cluster_raw").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_monthly=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
)

premium_cid = int(prof["mean_monthly"].idxmax())
at_risk_cid = int(prof["churn_rate"].idxmax())
remaining_cids = [int(c) for c in prof.index if c not in (premium_cid, at_risk_cid)]

# Assign readable business names to remaining clusters
cluster_name_map = {
    premium_cid: "Premium",
    at_risk_cid: "At-Risk",
}
other_names = ["Steady Family", "Core Value"]
for cid, bname in zip(sorted(remaining_cids), other_names):
    cluster_name_map[cid] = bname

df["segment_id"] = df["cluster_raw"]
df["segment_name"] = df["cluster_raw"].map(cluster_name_map)

print(f"=== PART C.2: SEGMENT PROFILE (K={CHOSEN_K}) ===")
for cid, row in prof.iterrows():
    print(
        f"Cluster {cid} ({cluster_name_map[cid]}): "
        f"n={int(row['size'])} | tenure={row['mean_tenure']:.1f}m | "
        f"hrs/wk={row['mean_hours']:.1f} | monthly=INR {row['mean_monthly']:.1f} | "
        f"churn={row['churn_rate']*100:.2f}%"
    )

# New subscriber assignment by hand: tenure=4, hours_watched_per_week=15, monthly_recharge_inr=520
new_sub_raw = np.array([[4.0, 15.0, 520.0]])
new_sub_scaled = scaler_km.transform(new_sub_raw)[0]
dists = np.linalg.norm(km_final.cluster_centers_ - new_sub_scaled, axis=1)
pred_cid = int(km_final.predict(new_sub_raw)[0])

print("\n--- New Subscriber Hand Assignment (tenure=4, hrs=15, monthly=520) ---")
print("Scaled point:", np.round(new_sub_scaled, 4))
for cid, d_val in enumerate(dists):
    print(f"  Distance to cluster {cid} ({cluster_name_map[cid]}): {d_val:.4f}")
print(f"  Nearest cluster by distance: {int(np.argmin(dists))} ({cluster_name_map[int(np.argmin(dists))]}) | kmeans.predict: {pred_cid}")

segments_out = df[["subscriber_id", "segment_id", "segment_name"]].copy()
segments_out.to_csv(os.path.join(OUT_DIR, "segments.csv"), index=False)
print(f"Saved outputs/segments.csv with shape={segments_out.shape}\n")

# 3a. Correlation matrix among viewing features
view_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr_mat = df[view_cols].corr()
print("=== PART C.3a: VIEWING CORRELATION MATRIX ===")
print(corr_mat.round(3).to_string())
print("Pairs with |r| > 0.90:")
for i in range(len(view_cols)):
    for j in range(i + 1, len(view_cols)):
        r_val = corr_mat.iloc[i, j]
        if abs(r_val) > 0.90:
            print(f"  {view_cols[i]} -- {view_cols[j]}: {r_val:.3f}")
print()

# 3b. Spend model on churned == 0 predicting next_cycle_recharge_inr
spend_cols = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
active_df = df[df["churned"] == 0].dropna(subset=["next_cycle_recharge_inr"]).copy()
X_sp = active_df[spend_cols]
y_sp = active_df["next_cycle_recharge_inr"].astype(float)

X_sp_tr, X_sp_te, y_sp_tr, y_sp_te = train_test_split(X_sp, y_sp, test_size=0.20, random_state=42)
print(f"=== PART C.3b: SPEND MODEL (churned=0) | train={len(X_sp_tr)}, test={len(X_sp_te)} ===")

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

lin_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
lin_pipe.fit(X_sp_tr, y_sp_tr)

ridge_grid = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
    param_grid={"reg__alpha": alphas},
    cv=5,
    scoring="r2",
    n_jobs=-1,
)
ridge_grid.fit(X_sp_tr, y_sp_tr)

lasso_grid = GridSearchCV(
    Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
    param_grid={"reg__alpha": alphas},
    cv=5,
    scoring="r2",
    n_jobs=-1,
)
lasso_grid.fit(X_sp_tr, y_sp_tr)

best_ridge = ridge_grid.best_estimator_
best_lasso = lasso_grid.best_estimator_

for name, model, alpha_info, cv_r2 in [
    ("LinearRegression", lin_pipe, "N/A", "N/A"),
    ("Ridge", best_ridge, ridge_grid.best_params_["reg__alpha"], f"{ridge_grid.best_score_:.4f}"),
    ("Lasso", best_lasso, lasso_grid.best_params_["reg__alpha"], f"{lasso_grid.best_score_:.4f}"),
]:
    preds_te = model.predict(X_sp_te)
    te_r2 = r2_score(y_sp_te, preds_te)
    te_mae = mean_absolute_error(y_sp_te, preds_te)
    te_rmse = float(np.sqrt(mean_squared_error(y_sp_te, preds_te)))
    print(f"  {name:16s} | alpha={str(alpha_info):6s} | CV R2={str(cv_r2):6s} | Test R2={te_r2:.4f} | MAE={te_mae:.2f} | RMSE={te_rmse:.2f}")

# 3c. Zero coefficients in best Lasso
lasso_coefs = best_lasso.named_steps["reg"].coef_
zero_feats = [col for col, c in zip(spend_cols, lasso_coefs) if c == 0.0]
print("Lasso zero coefficients:", zero_feats)
for col, c in zip(spend_cols, lasso_coefs):
    print(f"  Lasso coef {col:24s}: {c:+.4f}")
print()

# 3d. Stability across 5 subsamples (80% of X_sp_tr, random_state=0..4) for hours_watched_per_week
hrs_idx = spend_cols.index("hours_watched_per_week")
lin_hrs_coefs = []
ridge30_hrs_coefs = []

for k in range(5):
    sub_X = X_sp_tr.sample(frac=0.8, random_state=k)
    sub_y = y_sp_tr.loc[sub_X.index]

    m_lin = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(sub_X, sub_y)
    m_r30 = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(sub_X, sub_y)

    lin_hrs_coefs.append(float(m_lin.named_steps["reg"].coef_[hrs_idx]))
    ridge30_hrs_coefs.append(float(m_r30.named_steps["reg"].coef_[hrs_idx]))

print("=== PART C.3d: COEFFICIENT STABILITY (hours_watched_per_week) ===")
print(f"  LinearRegression coefs: {[round(v, 3) for v in lin_hrs_coefs]} | pop std (ddof=0): {np.std(lin_hrs_coefs, ddof=0):.3f}")
print(f"  Ridge(alpha=30)  coefs: {[round(v, 3) for v in ridge30_hrs_coefs]} | pop std (ddof=0): {np.std(ridge30_hrs_coefs, ddof=0):.3f}\n")

# 4. Revenue at risk on the 480 test subscribers
test_merged = (
    test_scores.merge(df, on="subscriber_id", how="left", suffixes=("", "_full"))
)
test_merged["predicted_next_recharge_inr"] = best_ridge.predict(test_merged[spend_cols])
test_merged["revenue_at_risk_inr"] = (
    test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"]
)

top15 = test_merged.sort_values("revenue_at_risk_inr", ascending=False).head(15).copy()
top15_out = top15[[
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]].copy()
top15_out["predicted_next_recharge_inr"] = top15_out["predicted_next_recharge_inr"].round(2)
top15_out["revenue_at_risk_inr"] = top15_out["revenue_at_risk_inr"].round(2)

top15_out.to_csv(os.path.join(OUT_DIR, "retention_priority.csv"), index=False)
print("=== PART C.4: TOP 15 REVENUE AT RISK (TEST SET) ===")
print(top15_out.to_string(index=False))
print(f"Sum of top-15 revenue_at_risk_inr: INR {top15['revenue_at_risk_inr'].sum():,.2f}")
print(f"Actually churned among top 15: {int(top15['churned'].sum())} / 15")
