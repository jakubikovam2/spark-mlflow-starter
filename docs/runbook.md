# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | Sign in as `admin` with your local Grafana password. |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Troubleshooting Notes (Observed During Local Setup)

- **Port Conflicts (`POSTGRES_PORT`):** If a local PostgreSQL instance already binds host port `5432`, set `POSTGRES_PORT=5433` in `.env`. Containers inside `mlops-net` (`spark-jupyter`, `mlflow`, `grafana`) still connect to `postgres:5432` internally; host-side CLI commands should use `localhost:5433`.
- **Cloudflare R2 Credentials Hygiene:** Keep `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` strictly in local `.env` (gitignored) and never commit populated values to `.env.example` (otherwise CI `gitleaks` and `test_r2_download_configuration_and_scripts` fail).
- **Standalone Milestone 4 Execution (Outside Docker):** When running `src/04_drift_monitoring.py` from the host virtualenv (`uv run`), override container hostnames with localhost URLs:
  ```bash
  PROMETHEUS_PUSHGATEWAY_URL=http://localhost:9091 \
  MONITORING_POSTGRES_DSN=postgresql://mlops:mlops_local_dev@localhost:5432/mlops_monitoring \
  PYTHONPATH=. uv run python src/04_drift_monitoring.py \
    --reference data/raw_T0_train.parquet \
    --current data/predictions_T2_drift.parquet \
    --batch-name T2_drift \
    --html-report reports/drift_T2_drift.html
  ```
- **Grafana Alerts & Prometheus Scrape Cadence:** Prometheus scrapes Pushgateway every `5s` (`infra/prometheus/prometheus.yml`) and Grafana evaluates provisioned alert rules every `10s` (`infra/grafana/provisioning/alerting/drift_alerts.yml`). Wait ~15 seconds after `make monitor` before refreshing `http://localhost:3000/alerting/list` or checking:
  ```bash
  curl -fsS http://localhost:9091/metrics | grep mlops_
  # curl prompts for the local Grafana password. Keep it out of shell history.
  curl -fsS --user admin http://localhost:3000/api/alertmanager/grafana/api/v2/alerts
  ```
