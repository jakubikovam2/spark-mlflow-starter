# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

<!-- TODO: Document:
1. Rolling window definitions (`7d` and `30d` window boundaries in PySpark) and why `rowsBetween` / `rangeBetween` avoids future leakage.
2. Entity key (`emp_id`), `timestamp_field` (`event_timestamp`), and `created_timestamp_column` configuration in `feature_repo/features.py`.
3. How `store.get_historical_features()` performs point-in-time joins when training on `T0`.
-->

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** <!-- TODO -->

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

<!-- TODO: Summarize your model comparison from `notebooks/sandbox.ipynb` and your automated promotion rule in `src/02_train_model.py`. -->

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| LightGBM (Challenger) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

- **Promotion Gate Logic:** <!-- TODO: Describe which metric decides promotion and how MlflowClient handles missing initial @champion -->

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

### Monitoring & Alerting Architecture
- **Drift Engine:** Evidently AI `0.7.23` (`DataDriftPreset(method="psi")`, `ValueDrift(column="prediction_proba", method="psi")` when prediction probabilities exist in both frames, and `MissingValueCount(column="enps_score")`) in [`src/04_drift_monitoring.py`](../src/04_drift_monitoring.py).
- **Metric Sinks:**
  - **Prometheus Pushgateway (`job="corptech_churn_drift"`, `grouping_key={"batch": batch_name}`)** scraped every `5s` by Prometheus (`honor_labels: true`), feeding the pre-provisioned Grafana dashboard **CorpTech Churn MLOps — Drift & Data Quality Monitor**.
  - **PostgreSQL (`mlops_monitoring.drift_runs`)** storing immutable per-batch audit history (`evaluated_at`, `batch_name`, `model_name`, `model_version`, `dataset_drift_detected`, `drifted_features_share`, `max_feature_psi`, `prediction_drift_score`, `enps_missing_ratio`, `daily_hours_mean`, `mean_predicted_prob`, `report_path`).
- **Alerting Thresholds:**
  - **Dataset Drift Detected (`critical`):** Fires when `max(mlops_dataset_drift_detected) > 0`. The monitoring script flags dataset drift if `drifted_features_share >= 0.30`, `prediction_proba` PSI `>= 0.20`, or any non-calendar behavioral/HR/survey feature exhibits severe covariate shift (`PSI >= 0.25`). Calendar-aging columns (`tenure_years`, `months_since_promotion`) are still published to Prometheus for visibility, but do not trigger false alarms during healthy monthly progression (`T0 -> T1`).
  - **Upstream eNPS Missing Values Spike (`warning`):** Fires when `max(mlops_missing_value_ratio{feature="enps_score"}) > 0.05` (`> 5%` NULLs).

### Observed Batch Comparison (`T0` Reference vs. `T1_normal` & `T2_drift` — Real 200-Day R2 Dataset)

*(Verified against the live local monitoring stack on the real 200-day Cloudflare R2 dataset: `T0` = `211,051` rows, `T1` = `20,781` rows, `T2` = `20,781` rows. Re-run `make monitor` after Milestone 3 produces scored `predictions_T1_normal.parquet` and `predictions_T2_drift.parquet` to populate `Prediction Drift PSI` and `Mean Predicted Churn Prob`.)*

| Batch | Dataset Drift Detected | Drifted Features Share | `daily_hours` PSI | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | `False` (`STABLE`) | `0.1250` (`12.50%`) | `0.0043` | `0.0000` *(pre-M3)* | `0.000` (`0.0%`) | `5.28` | `0.0000` *(pre-M3)* |
| `T2_drift` | `True` (`DRIFT ALERT`) | `0.1875` (`18.75%`) | `4.4115` | `0.0000` *(pre-M3)* | `0.150` (`15.0%`, `3,117` NULLs) | `7.40` (`1.40x`) | `0.0000` *(pre-M3)* |

### Root-Cause Diagnosis & Remediation Plan
1. **Why `03_batch_inference.py` succeeds silently on `T2_drift`:** Because the training pipeline includes median imputation (`SimpleImputer(strategy="median")`) for numeric inputs and LightGBM/scikit-learn accept out-of-distribution numeric magnitudes (`+40%` `daily_hours`), batch scoring completes with exit code `0` and zero NaNs in predictions—producing silent prediction shift without crashing the job.
2. **Root Causes Identified on `T2_drift`:**
   - **Severe Covariate Shift (`daily_hours` PSI = `4.4115`, mean `5.28 -> 7.40`, `+40%`):** Indicates either a real operational workload surge (e.g. crunch period/overtime) or an upstream timesheet unit/aggregation bug (e.g. duplicate entries not deduplicated before feature build).
   - **Upstream Data-Quality Regression (`enps_score` `15.0%` / `3,117` NULLs vs. `0.0%` baseline):** Indicates a broken pulse-survey ingestion or join pipeline dropping eNPS records.
3. **Recommended Remediation Steps:**
   - **Do NOT immediately retrain on `T2_drift`:** Retraining on corrupted `enps_score` NULLs or buggy timesheet hours would bake upstream data defects into the production model.
   - **Add an upstream Data Quality (DQ) gate** before batch inference to quarantine batches with `enps_score` NULL ratio `> 5%` or `daily_hours` PSI `> 0.25` and notify Data Engineering.
   - **Triage upstream pipelines first:** Verify timesheet deduplication and survey ETL ingestion; only schedule model retraining (and evaluate a new `@champion` via Milestone 2) once upstream data integrity is confirmed and the shift is verified as genuine business change.

### Grafana Dashboard Screenshots

- **Drift & Data Quality Monitor (`T1_normal` = `STABLE` vs. `T2_drift` = `DRIFT ALERT` & `15%` `enps_score` NULLs):**

  ![Grafana Drift & Data Quality Dashboard](images/grafana_drift_dashboard.png)

- **Grafana Alert Rules (`Dataset Drift Detected` & `Upstream eNPS Missing Values Spike` — `2 firing`):**

  ![Grafana Alert Rules Firing](images/grafana_alert_rules_firing.png)
