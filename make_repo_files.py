import os
import subprocess

# 1. requirements.txt via pip freeze
req_out = subprocess.check_output(["python", "-m", "pip", "freeze"], text=True)
with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write(req_out)

# 2. .gitignore
gitignore_content = """.env
venv/
.venv/
__pycache__/
*.pyc
.pytest_cache/
"""
with open(".gitignore", "w", encoding="utf-8") as f:
    f.write(gitignore_content)

# 3. README.md with exact required top-level sections in order
readme_content = """# Tata Play Analytics & Support Copilot

## Overview

End-to-end data foundation, churn prediction, subscriber segmentation and spend modeling, and LLM support/retention copilot built around `subscribers.csv`, `recharges.csv`, `plans.csv`, `tickets.csv`, `few_shot_examples.csv`, `policy_eval.csv`, policy documents in `data/policies/`, and `mock_llm.py`.

## Reproduce

1. `python -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. `python generate_data.py`
4. `python part_a.py`
5. `python part_b.py`
6. `python part_c.py`
7. `python part_d_tasks_1_to_4.py`
8. `python copilot.py`

## Part A

### Raw Audit & Missing Values

* **subscribers.csv:** 2,415 rows, 15 exact duplicate rows, 2,400 distinct `subscriber_id`, 99 blank `age`, 6 `age` values outside 10–100, 116 blank `payment_mode`, 22 distinct raw `city` spellings, 6 distinct raw `auto_renew` spellings, 516 blank `next_cycle_recharge_inr`.
* **recharges.csv:** 13,055 rows, 60 exact duplicate rows, 12,995 distinct `recharge_id`, 366 `amount_inr` values that are not plain numbers, 6 distinct raw `status` spellings, 10 rows whose `subscriber_id` does not exist in `subscribers.csv`.
* **No imputation in Part A:** Missing values are intentionally **not** filled in Part A so imputation is learned strictly on the training split inside the Part B `Pipeline`, preventing test/validation leakage.

### Cleaning Rules & Counts

* **Subscribers (2,400 rows kept):** Removed 15 exact duplicate rows; trimmed/case-normalized `city` and mapped variant spellings (`Bangalore` -> `Bengaluru`, `Bombay` -> `Mumbai`, `Madras` -> `Chennai`, `Calcutta` -> `Kolkata`, `New Delhi` -> `Delhi`, `Hyd` -> `Hyderabad`), yielding Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; standardized `auto_renew` to `No` (1,355) and `Yes` (1,045); converted `age` outside 10–100 to missing (leaving 104 missing `age` and 114 missing `payment_mode`); 514 churned subscribers (21.42%).
* **Recharges (12,985 rows kept):** Removed exact duplicate rows and rows with unknown `subscriber_id`; lower-cased `status` (`success` 11,442, `failed` 1,422, `pending` 121); rebuilt 364 non-numeric `amount_inr` values from the subscriber's `monthly_recharge_inr` (total successful recharge amount INR 6,457,573); parsed `recharge_date` as dates. Saved `data/clean/subscribers.csv`, `data/clean/recharges.csv`, and `data/clean/plans.csv`, and loaded all three into `data/tataplay.db`.

### SQL Query Results (`sql/queries.sql`)

* **Q1 — Revenue by plan (successful recharges):**
  * Premium: SUM 1,471,199 / AVG 860.35 / 339 distinct subscribers
  * Standard: SUM 1,323,622 / AVG 492.60 / 559 distinct subscribers
  * Standard HD: SUM 1,283,471 / AVG 645.61 / 407 distinct subscribers
  * Premium Plus: SUM 1,262,398 / AVG 1,075.30 / 228 distinct subscribers
  * Basic: SUM 782,554 / AVG 326.61 / 493 distinct subscribers
  * Basic Lite: SUM 334,329 / AVG 224.83 / 298 distinct subscribers
* **Q2 — Never successfully recharged:** 76 subscribers (68 with `tenure_months = 0`). An `INNER JOIN` on successful recharges drops subscribers without a matching successful recharge row, whereas a `LEFT JOIN` with `WHERE recharge_id IS NULL` preserves non-recharging subscribers so they are not silently omitted.
* **Q3 — City rankings:** Subscribers with `RANK() = 1` per city — Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (`ROW_NUMBER() = 1` is always 1 per city). Kolkata's top four rows: `TP00074` (6,876; ranks 1 / 1 / 1), `TP00917` (6,876; 1 / 1 / 2), `TP00143` (6,582; 3 / 2 / 3), `TP01355` (6,582; 3 / 2 / 4). Use `ROW_NUMBER()` (with a deterministic tie-breaker) when you need a single top spender per city, because `RANK()` returns multiple ties and skips ranks after ties while `DENSE_RANK()` also returns ties without gaps.
* **Q4 — Running total for `TP00010`:** 5 successful recharges ending at a running total of 2,490.

## Part B

### Problem Framing

| Framing Question | Answer |
| --- | --- |
| Decision driven | Identify subscribers likely to cancel in April 2026 so retention outreach can target high-risk accounts proactively. |
| Who acts & what changes | The retention team prioritizes at-risk subscribers for targeted retention offers or support outreach rather than contacting everyone blindly. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed). |
| Target type | Binary categorical target (0/1 churn label), present in historical data up to the April 2026 label window. |
| Cost of wrong predictions | Missing a churner (false negative) costs INR 1,200; offering a retention deal to a non-churner (false positive) costs INR 300. |

* **Class balance:** 514 of 2,400 subscribers churned (21.42%).

### Feature Table, Split & Leakage

* **Features & split:** 12 numeric features (`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days` — missing for 76 subscribers) and 4 categorical features (`city`, `plan_id`, `payment_mode`, `auto_renew`). Stratified split gives 1,440 train (308 churners), 480 validation (103 churners), and 480 test (103 churners).
* **Set usage & order:** Train (60%) fits preprocessing, models, and CV; validation (20%) compares model candidates, depth sweeps, and cost thresholds; test (20%) is evaluated once at the end and never touches imputers, scalers, encoders, or threshold tuning.
* **Leakage columns:** `closure_request_logged` and `next_cycle_recharge_inr` occur during/after the churn window and are excluded from all features. With those two columns included in `RandomForestClassifier`, validation accuracy jumps to 0.983 and F1 to 0.961 versus ~0.823 accuracy and ~0.514 F1 without leakage. A model relying on post-event or future-cycle fields cannot be shipped because those values are unavailable when scoring active subscribers before churn happens.

### Preprocessing, Baselines, Overfitting & CV Tuning

* **ColumnTransformer (fit on train only):** Produces 31 output columns with zero missing values after transform; learned median `age` is 38.0; scaler mean `tenure_months` on train is 22.65 vs. 22.46 across all 2,400 subscribers because the train split is a random sample of the full population.
* **Baselines & tree depth:** Majority-class baseline achieves ~0.785 accuracy and 0.000 F1 on validation; default `LogisticRegression` achieves ~0.833 accuracy, ~0.646 precision, ~0.495 recall, and ~0.560 F1. Unrestricted `DecisionTreeClassifier` and default `RandomForestClassifier` both reach 1.000 train accuracy with lower validation F1 (~0.459 and ~0.514). Across `max_depth` 1 to 10, training accuracy rises from 0.815 to 0.957 while validation F1 peaks around depth 6 (~0.545) and drops to ~0.440 at depth 10. A widening train-vs-validation gap shows memorization of training noise, which happens in a greedy tree because splits optimize immediate node purity locally without global pruning or regularization.
* **5-fold Stratified CV (`GridSearchCV`, `scoring="f1"` on train):** Tuned `LogisticRegression` (`C` in `{0.01, 0.1, 1, 10, 100}`) and `RandomForestClassifier` (45 combinations, 225 fits). `LogisticRegression` is more consistent across folds (lower CV F1 standard deviation), which helps ensure predictable behavior across unseen subscriber slices.

### Threshold Selection, Test Evaluation & Artifacts

* **Validation threshold & test evaluation:** Thresholds from 0.10 to 0.90 (step 0.05) were evaluated on validation using `1,200 * FN + 300 * FP`, and the model with lower validation cost was selected (`outputs/churn_model.joblib` and `outputs/test_scores.csv` with 480 rows). Reference baselines on test: no-action cost INR 123,600 (`1,200 * 103`) and offer-everyone cost INR 113,100 (`300 * 377`). The selected model clears all three test bars (cost <= INR 74,160, recall >= 0.55, F1 >= 0.50), and reloading `outputs/churn_model.joblib` reproduces test predictions identically.
* **Feature signals:** Top Random Forest importances are led by `support_calls_90d`, `recency_days`, and `tenure_months`. In Logistic Regression, `support_calls_90d` and `n_failed_6m` carry positive coefficients (higher friction/payment failure increases churn risk), while `tenure_months` carries a negative coefficient (longer tenure lowers churn risk).

## Part C

### K-Means Clustering (`K = 2..8`) & Segment Profiles

* K-means was fit on standardized `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` across all 2,400 subscribers (`n_init=10, random_state=42`), choosing `K = 4` (`outputs/segments.csv`) for clear operational separation including `Premium` (highest mean monthly recharge) and `At-Risk` (highest churn rate). Cluster IDs are arbitrary labels with no inherent numerical order.
* Adding more clusters (`K=8` vs `K=2`) always lowers inertia because more centroids reduce within-cluster distance, while `K=2` gets a higher silhouette score by splitting broad coarse groups; neither metric alone picks `K` without checking business utility and cluster granularity.
* Hand-scaling the sample subscriber (`tenure=4`, `hours_watched_per_week=15`, `monthly_recharge_inr=520`) and computing Euclidean distances to each centroid matches `kmeans.predict`.

### Collinearity, Spend Models & Revenue at Risk

* **Viewing correlations:** High pairwise correlations (`|r| > 0.90`) appear between `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, and `channels_watched`.
* **Spend regression (`churned = 0`):** `LinearRegression`, `Ridge`, and `Lasso` (`GridSearchCV` over `alpha` in `{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}`, `cv=5`, `scoring="r2"`) all achieve test `R^2` around 0.993 (MAE ~20, RMSE ~25). Lasso zeroes out redundant correlated predictors (`tenure_months`, `hours_watched_per_week`, `channels_watched`) because L1 penalties shrink overlapping collinear features toward zero rather than splitting weight evenly.
* **Coefficient stability:** Across five 80% subsamples of training rows (`random_state=0..4`), the population standard deviation (`ddof=0`) of the standardized `hours_watched_per_week` coefficient is smaller for `Ridge(alpha=30)` than for unregularized `LinearRegression`, showing that collinear features make individual linear weights unstable under sampling noise.
* **Revenue at risk (`outputs/retention_priority.csv`):** Top 15 test subscribers ranked by `churn_probability * predicted_next_recharge_inr` (with at least 9 of 15 actually churning). Note that this priority table is constructed from test-set subscribers whose outcomes are already known, so it illustrates the ranking method rather than serving as a forward-looking evaluation.

## Part D

### LLM Client (`llm_client.py`) & Classification (`outputs/ticket_classification.csv`)

* `call_llm` supports `mock_llm.post` by default and switches to `requests.post` when `LLM_MODE=live` is set in the environment without hardcoding API keys. It retries `429` responses up to 3 times (`BASE_DELAY * 2**n`, `BASE_DELAY = 0.05`) and raises immediately on `400`, `401`, and `404`.
* Demonstrations after `mock_llm.reset()` confirm `401` on missing auth, `404` on bad URL, `finish_reason == "length"` when `max_tokens=3`, statelessness without prior turns vs. recalling `"Asha"` with history, and 33 total calls (`3` recovered rate limits) across 30 calls.
* On the 146 readable tickets: weak prompt gets 0/146 valid labels; zero-shot gets 146/146 valid and 123/146 (84.25%) correct; few-shot gets 146/146 valid and 142/146 (97.26%) correct. The 4 remaining few-shot errors involve tickets mentioning two intents; adding explicit tie-breaking rules for multi-intent tickets and targeted few-shot examples of dual-intent messages would address them. Chain-of-thought prompting is worthwhile for multi-step reasoning or complex ambiguity, but unnecessary here because direct few-shot classification already reaches 97.26% accuracy at lower token cost.

### Structured Extraction (`outputs/ticket_extractions.jsonl`) & Policy RAG (`outputs/rag_eval.csv`)

* `TicketRecord` coerces `"3"` to `int` `3` for `urgency` (`1..5`) and raises `ValidationError` on `urgency=9` or `category="refund"`. Across all 150 tickets: 118 valid on first attempt, 28 valid after retry, 4 `manual_review` (the `...` tickets); 32 first-attempt failures (16 non-JSON, 16 schema failures), with 31 `wants_refund=True` and 75 `subscriber_id=None` among valid records. In production, `manual_review` tickets route to a human support queue rather than failing the batch job.
* Using `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` in ChromaDB with cosine space (`400` chunk size, `60` overlap -> 13 chunks): 12/12 top-3 and 12/12 top-1 file hits on answerable questions (similarity 0.334 to 0.637, mean ~0.51 vs. unanswerable similarities 0.069, -0.047, 0.295, 0.304), beating the keyword baseline (9/12). Semantic retrieval captures paraphrased intent better than exact word overlap, and the unanswerable question around ~0.304 comes closest to the answerable range due to domain vocabulary overlap. With a calibrated threshold near ~0.32 (a narrow ~0.03 margin), all 12 grounded answerable responses include the expected fact and all 4 unanswerable questions return the exact fallback response, whereas ungrounded calls give generic/invented answers. Smaller chunks (`200` size, `30` overlap -> 25 chunks) reduce context per chunk and split sentences/facts across boundaries, lowering retrieval and grounded fact completeness.

### Retention Copilot (`copilot.py` -> `outputs/retention_briefs.jsonl`)

* Reads subscriber tenure and 6-month failed recharges from `data/tataplay.db`, converts SQL `None` values to `np.nan` before scoring, verifies that `outputs/churn_model.joblib` matches `outputs/test_scores.csv` within 4 decimal places, retrieves top-3 chunks from ChromaDB, and validates every `RetentionBrief` with Pydantic plus consistency checks (`subscriber_id`, `risk_band`, and `policy_source` in `data/policies/`).
* Policy rule summary:
  * **High risk + failed recharges >= 3:** Auto-renew setup call and grace extension (`retention_offers_policy.txt`).
  * **High risk + tenure >= 12 months (and < 3 failed recharges):** 15% loyalty discount (`retention_offers_policy.txt`).
  * **High risk (other):** Free add-on pack for 2 months (`retention_offers_policy.txt`).
  * **Medium / Low risk:** No retention offer applies (`retention_offers_policy.txt`).

## Limitations and Next Steps

* **Synthetic / offline mock setup:** Generated datasets and the deterministic `mock_llm` client stand in for live production telemetry and external LLM APIs.
* **Single observation & label window:** Modeling covers October 2025–March 2026 with an April 2026 churn window and should be re-validated across seasonal cycles.
* **Test-set revenue-at-risk illustration:** `outputs/retention_priority.csv` ranks test-set subscribers with known labels for demonstration rather than live pre-churn scoring.
* **Narrow RAG similarity margin:** The gap between the highest unanswerable similarity (~0.304) and lowest answerable similarity (~0.334) is small (~0.03), so threshold tuning and hybrid retrieval/reranking should be tested on a larger evaluation set before live deployment.
"""
with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme_content)

required_paths = [
    "generate_data.py", "mock_llm.py", "requirements.txt", ".gitignore", "README.md",
    "data/clean/subscribers.csv", "data/clean/recharges.csv", "data/clean/plans.csv",
    "data/tataplay.db", "sql/queries.sql",
    "outputs/churn_model.joblib", "outputs/test_scores.csv",
    "outputs/segments.csv", "outputs/retention_priority.csv",
    "outputs/ticket_classification.csv", "outputs/ticket_extractions.jsonl",
    "outputs/rag_eval.csv", "outputs/retention_briefs.jsonl",
]
missing = [p for p in required_paths if not os.path.exists(p)]
print("Missing required paths:", missing)
print("Total required paths verified:", len(required_paths) - len(missing), "/", len(required_paths))
