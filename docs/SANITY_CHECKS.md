# Student Sanity Checks & Milestones Checkpoints

Use these self-verification checkpoints after setting up the stack and after completing each milestone. All expected counts and metrics below reflect the real **200-day CorpTech Cloudflare R2 dataset (`R2_PREFIX=course-2026/archives`)**, with an `--synthetic` comparison table at the end.

---

## Checkpoint 0 — Local Infrastructure & `.env`

1. Confirm all 8 long-running services are up (`postgres`, `redis`, `mlflow` showing `healthy`; `minio-init` `Exited (0)`):
   ```bash
   docker compose ps -a
   ```
2. Check HTTP health endpoints in a browser or shell:
   - JupyterLab (`http://localhost:8888/api`) → HTTP `200`
   - MLflow UI (`http://localhost:5000/health`) → `OK`
   - MinIO S3 (`http://localhost:9000/minio/health/live`) → HTTP `200` *(Console: `http://localhost:9001`)*
   - Prometheus (`http://localhost:9090/-/healthy`) → `Prometheus Server is Healthy.`
   - Pushgateway (`http://localhost:9091/-/healthy`) → `OK`
   - Grafana (`http://localhost:3000/api/health`) → `database: ok`
3. Verify starter tests, lint, and Feast configuration inside `spark-jupyter`:
   ```bash
   make test                    # PowerShell: .\scripts\run.ps1 -Task test (26 passed initially)
   make lint                    # PowerShell: .\scripts\run.ps1 -Task lint
   docker compose exec -T spark-jupyter feast -c feature_repo plan
   ```
   > **Note:** `POSTGRES_PORT=5433` only affects the host port mapping in `.env`; inside `spark-jupyter`, `MONITORING_POSTGRES_DSN` always connects to `postgres:5432`.

---

## Checkpoint 1 — Cloudflare R2 Landing Zone (`./data/landing`)

Verify the downloaded and unpacked raw files without re-downloading:

```bash
./scripts/download_data.sh --verify-only
# Windows PowerShell: .\scripts\download_data.ps1 -VerifyOnly
```

Expected output (`SUCCESS: All 10 required datasets are present and verified.`):

| Folder | Format | Expected Files | Used by `seed_data.py`? |
| :--- | :--- | :---: | :---: |
| `clients/` | CSV | `1` | No *(Lakehouse CRM)* |
| `projects/` | CSV | `1` | No *(Lakehouse CRM)* |
| `survey_questions/` | JSON | `1` | Referenced for `Q01`–`Q05` scale |
| `employees/` | Daily CSV (`date=*/part-*.csv`) | `200` | **Yes** |
| `timesheets/` | Daily Parquet (`date=*/part-*.parquet`) | `200` | **Yes** |
| `fx_rates/` | Weekday JSON (`date=*`) | `142` | No *(Lakehouse Finance)* |
| `invoices/` | Daily JSONL (`date=*`) | `200` | No *(Lakehouse Finance)* |
| `expenses/` | Daily CSV (`date=*`) | `200` | No *(Lakehouse Finance)* |
| `crm_events/` | Daily JSONL (`date=*`) | `200` | No *(Lakehouse CRM)* |
| `employee_surveys/` | Pulse JSONL (`date=*/part-*.jsonl`) | `16` | **Yes** |

---

## Checkpoint 2 — Time-Split Parquets (`T0`, `T1`, `T2`)

After running `make seed-data` (`.\scripts\run.ps1 -Task seed-data`), inspect `data/seed_manifest.json` (`"mode": "from_landing"`) and verify the Parquets in read-only Python:

```bash
docker compose exec -T spark-jupyter python -c "
import pandas as pd
for name, fn in [('T0','raw_T0_train.parquet'), ('T1','raw_T1_prod_normal.parquet'), ('T2','raw_T2_prod_drift.parquet')]:
    df = pd.read_parquet(f'data/{fn}')
    print(name, df.shape, df['emp_id'].nunique(), df['event_timestamp'].min().date(), df['event_timestamp'].max().date(), 'dups=', df.duplicated(['emp_id','event_timestamp']).sum(), 'nulls=', df.isna().sum()[lambda s: s>0].to_dict())
"
```

Expected values (real R2 dataset):

| File | Shape `(rows, cols)` | Unique `emp_id` | Date Range (UTC) | Nulls | Key Expected Stats |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `data/raw_T0_train.parquet` | `(211051, 19)` | `1,200` | `2026-01-01` – `2026-06-30` | `{}` *(none)* | `churned_within_30d` mean = `1.55%` (`3,262` rows); `daily_hours` mean `5.50`, median `7.50` |
| `data/raw_T1_prod_normal.parquet` | `(20781, 18)` | `1,099` | `2026-07-01` – `2026-07-19` | `{}` *(none)* | Target column absent; `daily_hours` mean `5.28` |
| `data/raw_T2_prod_drift.parquet` | `(20781, 18)` | `1,099` | `2026-08-01` – `2026-08-19` | `{'enps_score': 3117}` (`15.0%`) | Target column absent; `daily_hours` mean `7.40` (**`1.40x`** vs `T1`) |

- `dups` on `['emp_id', 'event_timestamp']` must be `0` across all three splits.
- `T0` max timestamp (`2026-06-30`) `<` `T1` min (`2026-07-01`) `<` `T2` min (`2026-08-01`).

---

## Checkpoint 3 — Milestone 1: PySpark Rolling Features & Feast Store

After completing `feature_repo/features.py` + `src/01_build_features.py` and running `make build-features`:

1. **MinIO (`http://localhost:9001` or `boto3`):**
   - `feast-offline` bucket contains both `features/employee_churn_features.parquet` (built with `rowsBetween(-6, 0)` and `rowsBetween(-29, 0)`) and `registry/registry.db`.
2. **Feast Registry (`feast -c feature_repo`):**
   - `feast -c feature_repo entities list` shows `emp_id`.
   - `feast -c feature_repo feature-views list` lists your `FeatureView`.
3. **Point-in-time historical & Redis online check:**
   - Calling `store.get_historical_features(...)` on a small sample of `T0` rows preserves exact row count (`211,051` for full `T0`) with non-null rolling features.
   - Calling `store.get_online_features(...)` for an active employee (`EMP_0001`) returns non-null feature values from Redis (`localhost:6379`).

---

## Checkpoint 4 — Milestone 2: Temporal Split, MLflow & `@champion`

After completing `notebooks/sandbox.ipynb` + `src/02_train_model.py` and running `make train`:

1. **Strict Temporal Split (`cutoff_date = 2026-05-15`):**
   - **Train (`event_timestamp < 2026-05-15`):** `158,434` rows, **`2,246` positives (`1.42%`)** across `84` unique churned employees.
   - **Validation (`event_timestamp >= 2026-05-15`):** `52,617` rows, **`1,016` positives (`1.93%`)** across `50` unique churned employees.
   - *Tip:* Because positive churn rate is imbalanced (~`1.5%`), check class weighting (`class_weight="balanced"` / `scale_pos_weight`) and probability threshold tuning for `business_profit_eur = (TP * 13_000) - (FP * 2_000)`.
   - *Tip:* Include `SimpleImputer(strategy="median")` inside your scikit-learn `Pipeline` so Milestone 3 does not crash when `T2` delivers `15%` `NULL` in `enps_score`.
2. **MLflow UI (`http://localhost:5000`):**
   - Experiment `corptech-employee-churn` has runs for at least 2 model families (e.g., Logistic Regression + LightGBM), each logging `roc_auc`, `f1`, `business_profit_eur`, feature-importance PNG artifact, and model `signature`.
   - Registered model `corptech_employee_churn` has a version assigned the `@champion` alias.

---

## Checkpoint 5 — Milestone 3: Decoupled Batch Inference

After completing `src/03_batch_inference.py` and running `make infer`:

- Verify `src/03_batch_inference.py` imports **nothing** from `src/02_train_model.py` and loads strictly `models:/corptech_employee_churn@champion`.
- Verify both prediction files exist and match row counts:
  - `data/predictions_T1_normal.parquet`: **`20,781`** rows, includes `emp_id`, `event_timestamp`, monitored input features, `prediction` (`0`/`1`), `prediction_proba` (`0.0 <= p <= 1.0`), `0` NaNs in predictions.
  - `data/predictions_T2_drift.parquet`: **`20,781`** rows, completes **without crashing** despite `3,117` (`15%`) `NULL` values in `enps_score`.

---

## Checkpoint 6 — Milestone 4: Evidently Drift, Pushgateway, Postgres & Grafana

After completing `src/04_drift_monitoring.py` and running `make monitor`:

| Check Target | Healthy Batch (`T1_normal`) | Drifted Batch (`T2_drift`) |
| :--- | :--- | :--- |
| **`daily_hours` PSI** *(vs `T0`)* | **`~0.0043`** *(stable)* | **`~4.4115`** *(severe covariate shift)* |
| **`enps_score` missing share** | **`0.00` (`0.0%`)** | **`0.15` (`15.0%`, `3,117` NULLs)** |
| **Feature drift count / share** *(raw 16 cols)* | `2` / `0.125` *(natural calendar growth in `months_since_promotion` & `tenure_years`)* | `3+` / `>= 0.188` *(+ `daily_hours` & `prediction_proba`)* |
| **Grafana Dashboard (`:3000`)** | Status **`STABLE`**; zero firing alerts | **`Dataset Drift Detected`** & **`Upstream eNPS Missing Values Spike`** (`> 5%`) **`FIRING`** |
| **HTML Reports (`./reports/`)** | `reports/drift_T1_normal.html` present | `reports/drift_T2_drift.html` present |

Verify live metric sinks directly:
```bash
# Pushgateway raw metrics
curl -fsS http://localhost:9091/metrics | grep mlops_

# Postgres audit history table
docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c \
  "SELECT batch_name, dataset_drift_detected, round(max_feature_psi::numeric, 3) AS max_psi, round(enps_missing_ratio::numeric, 3) AS enps_null, created_at FROM drift_runs ORDER BY id;"
```

---

## Reference Comparison: Real R2 (`from_landing`) vs. `--synthetic`

| Property | Real R2 Dataset (`make seed-data`) | Offline Fallback (`make seed-data-synthetic`) |
| :--- | :---: | :---: |
| Employees (`EMP_*`) | `1,200` (`T0`), `1,099` (`T1`/`T2`) | `600` (all splits) |
| `T0` / `T1` / `T2` rows | `211,051` / `20,781` / `20,781` | `108,600` / `18,600` / `18,600` |
| `T1` end date | `2026-07-19` *(200-day student slice)* | `2026-07-31` |
| `T0` positive churn rate | `1.55%` *(realistic class imbalance)* | `19.47%` |
| `daily_hours` mean (`T0` / `T1` → `T2`) | `5.50` / `5.28` → `7.40` (`1.40x`) | `8.04` / `8.04` → `11.28` (`1.40x`) |
| `T2` `enps_score` NULL share | `15.0%` (`3,117` rows) | `15.0%` (`2,790` rows) |
