import os, joblib
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

os.makedirs("outputs", exist_ok=True)
SNAP = pd.Timestamp("2026-03-31")
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
rech["dt"] = pd.to_datetime(rech["recharge_date"])
rw = rech[rech["dt"] <= SNAP]
s_ok, s_bad = rw[rw["status"] == "success"], rw[rw["status"] == "failed"]

df = subs.merge(s_ok.groupby("subscriber_id").size().rename("n_success_6m"), on="subscriber_id", how="left")
df = df.merge(s_bad.groupby("subscriber_id").size().rename("n_failed_6m"), on="subscriber_id", how="left")
df = df.merge(((SNAP - s_ok.groupby("subscriber_id")["dt"].max()).dt.days).rename("recency_days"), on="subscriber_id", how="left")
df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)

num_cols = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
            "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
            "n_success_6m", "n_failed_6m", "recency_days"]
cat_cols = ["city", "plan_id", "payment_mode", "auto_renew"]
feats = num_cols + cat_cols
y = df["churned"].astype(int)
print(f"Rows={len(df)}, Churners={int(y.sum())} ({y.mean()*100:.2f}%), Missing recency={int(df['recency_days'].isna().sum())}")

X_tmp, X_te, y_tmp, y_te = train_test_split(df, y, test_size=0.20, stratify=y, random_state=42)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
print(f"Splits -> Train:{len(X_tr)} ({int(y_tr.sum())}), Val:{len(X_va)} ({int(y_va.sum())}), Test:{len(X_te)} ({int(y_te.sum())})")

def mk_pre(nc, cc):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), nc),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cc),
    ])

lk_c = num_cols + ["next_cycle_recharge_inr"] + cat_cols + ["closure_request_logged"]
lk_m = Pipeline([("pre", mk_pre(num_cols + ["next_cycle_recharge_inr"], cat_cols + ["closure_request_logged"])),
                 ("clf", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_tr[lk_c], y_tr)
cl_m = Pipeline([("pre", mk_pre(num_cols, cat_cols)),
                 ("clf", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_tr[feats], y_tr)
print(f"Leakage -> WITH acc={accuracy_score(y_va, lk_m.predict(X_va[lk_c])):.3f}, f1={f1_score(y_va, lk_m.predict(X_va[lk_c])):.3f} | "
      f"WITHOUT acc={accuracy_score(y_va, cl_m.predict(X_va[feats])):.3f}, f1={f1_score(y_va, cl_m.predict(X_va[feats])):.3f}")

pre = mk_pre(num_cols, cat_cols)
X_tr_t, X_va_t, X_te_t = pre.fit_transform(X_tr[feats]), pre.transform(X_va[feats]), pre.transform(X_te[feats])
med_age = float(pre.named_transformers_["num"].named_steps["imp"].statistics_[num_cols.index("age")])
sc_ten = float(pre.named_transformers_["num"].named_steps["sc"].mean_[num_cols.index("tenure_months")])
print(f"Out cols={X_tr_t.shape[1]}, Median age={med_age:.1f}, Tenure mean tr={sc_ten:.2f} vs all={df['tenure_months'].mean():.2f}, NaNs={np.isnan(X_tr_t).any()}")

print(f"Majority val: acc={accuracy_score(y_va, np.zeros_like(y_va)):.3f}, f1={f1_score(y_va, np.zeros_like(y_va), zero_division=0):.3f}")
lr0 = Pipeline([("pre", mk_pre(num_cols, cat_cols)), ("clf", LogisticRegression(max_iter=1000, random_state=42))]).fit(X_tr[feats], y_tr)
p0 = lr0.predict(X_va[feats])
print(f"LogReg base val: acc={accuracy_score(y_va, p0):.3f}, prec={precision_score(y_va, p0):.3f}, rec={recall_score(y_va, p0):.3f}, f1={f1_score(y_va, p0):.3f}")

dt0 = Pipeline([("pre", mk_pre(num_cols, cat_cols)), ("clf", DecisionTreeClassifier(random_state=42))]).fit(X_tr[feats], y_tr)
rf0 = Pipeline([("pre", mk_pre(num_cols, cat_cols)), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))]).fit(X_tr[feats], y_tr)
print(f"Unres DT: tr_acc={accuracy_score(y_tr, dt0.predict(X_tr[feats])):.3f}, va_f1={f1_score(y_va, dt0.predict(X_va[feats])):.3f}")
print(f"Def RF  : tr_acc={accuracy_score(y_tr, rf0.predict(X_tr[feats])):.3f}, va_f1={f1_score(y_va, rf0.predict(X_va[feats])):.3f}")
for d in range(1, 11):
    md = Pipeline([("pre", mk_pre(num_cols, cat_cols)), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))]).fit(X_tr[feats], y_tr)
    print(f"  depth={d:2d}: tr_acc={accuracy_score(y_tr, md.predict(X_tr[feats])):.3f}, va_f1={f1_score(y_va, md.predict(X_va[feats])):.3f}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_gs = GridSearchCV(Pipeline([("pre", mk_pre(num_cols, cat_cols)), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
                     {"clf__C": [0.01, 0.1, 1, 10, 100]}, scoring="f1", cv=cv, n_jobs=-1).fit(X_tr[feats], y_tr)
rf_gs = GridSearchCV(Pipeline([("pre", mk_pre(num_cols, cat_cols)), ("clf", RandomForestClassifier(random_state=42))]),
                     {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]},
                     scoring="f1", cv=cv, n_jobs=-1).fit(X_tr[feats], y_tr)
print(f"LR best={lr_gs.best_params_} F1={lr_gs.cv_results_['mean_test_score'][lr_gs.best_index_]:.3f} (std={lr_gs.cv_results_['std_test_score'][lr_gs.best_index_]:.3f})")
print(f"RF best={rf_gs.best_params_} F1={rf_gs.cv_results_['mean_test_score'][rf_gs.best_index_]:.3f} (std={rf_gs.cv_results_['std_test_score'][rf_gs.best_index_]:.3f})")

def eval_th(est, xv, yv):
    pr = est.predict_proba(xv)[:, 1]
    best_t, best_c = 0.5, 10**18
    for t in np.round(np.arange(0.10, 0.901, 0.05), 2):
        tn, fp, fn, tp = confusion_matrix(yv, (pr >= t).astype(int), labels=[0, 1]).ravel()
        c = 1200 * int(fn) + 300 * int(fp)
        if c < best_c: best_c, best_t = c, float(t)
    return best_t, best_c

rf_t, rf_vc = eval_th(rf_gs.best_estimator_, X_va[feats], y_va)
lr_t, lr_vc = eval_th(lr_gs.best_estimator_, X_va[feats], y_va)
print(f"Val thresholds -> RF:{rf_t:.2f} (INR {rf_vc:,}), LR:{lr_t:.2f} (INR {lr_vc:,})")
sel_name, sel_est, sel_t = ("Random Forest", rf_gs.best_estimator_, rf_t) if rf_vc <= lr_vc else ("Logistic Regression", lr_gs.best_estimator_, lr_t)
print(f"Selected: {sel_name} @ th={sel_t:.2f} | No-action=INR {1200*int(y_te.sum()):,}, All=INR {300*int((y_te==0).sum()):,}")

for lbl, est, th in [("RF", rf_gs.best_estimator_, rf_t), ("LR", lr_gs.best_estimator_, lr_t)]:
    yp = (est.predict_proba(X_te[feats])[:, 1] >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, yp, labels=[0, 1]).ravel()
    print(f"  {lbl}: TN={tn}, FP={fp}, FN={fn}, TP={tp}, P={precision_score(y_te, yp):.3f}, R={recall_score(y_te, yp):.3f}, F1={f1_score(y_te, yp):.3f}, Cost=INR {1200*fn+300*fp:,}")

rf_c = rf_gs.best_estimator_.named_steps["clf"]
rf_n = rf_gs.best_estimator_.named_steps["pre"].get_feature_names_out()
for i in np.argsort(rf_c.feature_importances_)[::-1][:5]:
    print(f"  TopRF {rf_n[i]}: {rf_c.feature_importances_[i]:.4f}")

lr_c = lr_gs.best_estimator_.named_steps["clf"]
lr_n = lr_gs.best_estimator_.named_steps["pre"].get_feature_names_out()
for f in ["tenure_months", "support_calls_90d", "n_failed_6m", "recency_days"]:
    for nm, vl in zip(lr_n, lr_c.coef_[0]):
        if nm.endswith(f"__{f}"):
            print(f"  LogReg {nm}: {vl:+.4f}")

joblib.dump(sel_est, "outputs/churn_model.joblib")
loaded = joblib.load("outputs/churn_model.joblib")
probs = sel_est.predict_proba(X_te[feats])[:, 1]
same = bool(np.array_equal((probs >= sel_t).astype(int), (loaded.predict_proba(X_te[feats])[:, 1] >= sel_t).astype(int)))
pd.DataFrame({"subscriber_id": X_te["subscriber_id"].values, "churn_probability": np.round(probs, 6), "churned": y_te.values}).to_csv("outputs/test_scores.csv", index=False)
print(f"Saved model & test_scores.csv | Reload match={same}")
