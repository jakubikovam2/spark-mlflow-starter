"""Tests for provisioning, Feast configuration, rolling features and temporal splitting."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_feast_feature_store_yaml_config() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "feature_repo" / "feature_store.yaml").read_text("utf-8"))
    assert cfg["project"] == "corptech_churn_mlops"
    assert cfg["registry"].startswith("s3://feast-offline/")
    assert cfg["online_store"]["type"] == "redis"
    assert cfg["online_store"]["connection_string"] == "redis:6379"
    assert cfg["offline_store"]["type"] == "file"


def test_prometheus_scrapes_pushgateway() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "infra" / "prometheus" / "prometheus.yml").read_text("utf-8"))
    jobs = {job["job_name"]: job for job in cfg["scrape_configs"]}
    assert "pushgateway" in jobs
    assert jobs["pushgateway"]["honor_labels"] is True
    assert "pushgateway:9091" in jobs["pushgateway"]["static_configs"][0]["targets"]


def test_grafana_provisioning_and_dashboard() -> None:
    ds_cfg = yaml.safe_load(
        (REPO_ROOT / "infra/grafana/provisioning/datasources/datasources.yml").read_text("utf-8")
    )
    datasources = {ds["uid"]: ds for ds in ds_cfg["datasources"]}
    assert "prometheus" in datasources
    assert "postgres-monitoring" in datasources
    assert datasources["postgres-monitoring"]["user"] == "$POSTGRES_USER"
    assert datasources["postgres-monitoring"]["secureJsonData"]["password"] == "$POSTGRES_PASSWORD"

    alerts_cfg = yaml.safe_load(
        (REPO_ROOT / "infra/grafana/provisioning/alerting/drift_alerts.yml").read_text("utf-8")
    )
    rules = alerts_cfg["groups"][0]["rules"]
    rule_uids = {rule["uid"] for rule in rules}
    assert {"mlops_dataset_drift_alert", "mlops_enps_missing_bug_alert"}.issubset(rule_uids)

    dashboard = json.loads(
        (REPO_ROOT / "infra/grafana/dashboards/mlops_drift_dashboard.json").read_text("utf-8")
    )
    dashboard_text = json.dumps(dashboard)
    for metric in (
        METRIC_DATA_DRIFT_PSI,
        METRIC_DATASET_DRIFT_SHARE,
        METRIC_DATASET_DRIFT_DETECTED,
        METRIC_PREDICTION_DRIFT_SCORE,
        METRIC_MISSING_VALUE_RATIO,
        METRIC_MEAN_PREDICTED_PROB,
    ):
        assert metric in dashboard_text
    assert "drift_runs" in dashboard_text


def test_sandbox_notebook_is_valid_nbformat_v4() -> None:
    nb = json.loads((REPO_ROOT / "notebooks" / "sandbox.ipynb").read_text("utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_makefile_recipes_use_tab_indentation() -> None:
    lines = (REPO_ROOT / "Makefile").read_text("utf-8").splitlines()
    in_target = False
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            in_target = False
            continue
        if ":" in line and not line.startswith("\t") and not line.startswith(" "):
            in_target = True
            continue
        if in_target and line.startswith(" "):
            raise AssertionError(f"Makefile recipe line uses spaces instead of TAB: {line!r}")


def test_rolling_features_observe_employee_and_time_boundaries() -> None:
    build = importlib.import_module("src.01_build_features")
    spark = build.get_spark_session("test-rolling-features", master="local[1]")
    try:
        # A single overtime day leaves the two windows at different times.
        rows = [("A", day, 8.0, 0, 0.5) for day in range(31, 1, -1)]
        rows.extend([("A", 1, 15.0, 1, 1.0), ("B", 1, 3.0, 0, 0.0)])
        frame = spark.createDataFrame(
            rows, ["emp_id", "event_timestamp", "daily_hours", "is_weekend_work", "billable_ratio"]
        )
        result = build.rolling_features(frame).collect()
    finally:
        spark.stop()

    by_day = {(r.emp_id, r.event_timestamp): r for r in result}
    assert len(result) == len(by_day) == len(rows)
    assert by_day["B", 1].avg_daily_hours_7d == 3.0
    assert by_day["A", 1].avg_daily_hours_7d == 15.0
    assert by_day["A", 7].avg_daily_hours_7d == 9.0
    assert by_day["A", 7].overtime_days_7d == 1
    assert by_day["A", 8].overtime_days_7d == 0
    assert by_day["A", 30].weekend_work_days_30d == 1
    assert by_day["A", 31].weekend_work_days_30d == 0
    assert by_day["A", 31].avg_daily_hours_30d == 8.0
    assert by_day["A", 31].avg_billable_ratio_30d == 0.5


def test_training_split_keeps_cutoff_in_validation(tmp_path: Path) -> None:
    training = importlib.import_module("src.02_train_model")
    path = tmp_path / "training.parquet"
    spine = pd.DataFrame(
        {
            "emp_id": ["A", "A", "B"],
            "event_timestamp": pd.to_datetime(["2026-05-15", "2026-05-14", "2026-05-16"], utc=True),
            training.TARGET: [1, 0, 0],
        }
    )
    spine.to_parquet(path, index=False)
    with patch.object(training, "FeatureStore") as store:
        lookup = store.return_value.get_historical_features
        lookup.return_value.to_df.return_value = spine.assign(avg_daily_hours_7d=[8.0, 6.0, 7.0])
        train, valid = training.temporal_split(path, tmp_path, "2026-05-15")

    pd.testing.assert_frame_equal(lookup.call_args.kwargs["entity_df"], spine)
    assert train["avg_daily_hours_7d"].tolist() == [6.0]
    assert valid["avg_daily_hours_7d"].tolist() == [8.0, 7.0]
    assert valid[training.TARGET].tolist() == [1, 0]


def test_docker_compose_and_spark_dockerfile_settings() -> None:
    dockerfile_text = (REPO_ROOT / "docker" / "spark-jupyter" / "Dockerfile").read_text("utf-8")
    assert "hadoop-aws-${HADOOP_AWS_VERSION}.jar" in dockerfile_text
    assert "aws-java-sdk-bundle-${AWS_SDK_VERSION}.jar" in dockerfile_text
    assert "uv sync --frozen --dev --no-install-project" in dockerfile_text
    assert "ENV PYTHONPATH=/opt/workspace" in dockerfile_text
    assert "corptech_workspace.pth" in dockerfile_text

    compose_cfg = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text("utf-8"))
    volumes = compose_cfg["services"]["spark-jupyter"]["volumes"]
    assert "./notebooks:/opt/workspace/notebooks" in volumes
    assert "./src:/opt/workspace/src" in volumes
    assert "./pyproject.toml:/opt/workspace/pyproject.toml:ro" in volumes
    assert "./uv.lock:/opt/workspace/uv.lock:ro" in volumes
    assert "./.env.example:/opt/workspace/.env.example:ro" in volumes

    mlflow_env = compose_cfg["services"]["mlflow"]["environment"]
    allowed_hosts = mlflow_env.get("MLFLOW_SERVER_ALLOWED_HOSTS", "")
    assert "mlflow:5000" in allowed_hosts
    assert "localhost:5000" in allowed_hosts


def test_r2_download_configuration_and_scripts() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text("utf-8")
    for expected in (
        "R2_ACCOUNT_ID=",
        "R2_BUCKET_NAME=",
        "R2_PREFIX=course-2026",
        "R2_STUDENT_ACCESS_KEY_ID=",
        "R2_STUDENT_SECRET_ACCESS_KEY=",
        "DATASET_DOWNLOAD_URL=",
    ):
        assert expected in env_example

    compose_cfg = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text("utf-8"))
    spark_env = compose_cfg["services"]["spark-jupyter"]["environment"]
    for key in (
        "R2_ACCOUNT_ID",
        "R2_BUCKET_NAME",
        "R2_PREFIX",
        "R2_STUDENT_ACCESS_KEY_ID",
        "R2_STUDENT_SECRET_ACCESS_KEY",
        "DATASET_DOWNLOAD_URL",
    ):
        assert key in spark_env

    for script_name in ("download_data.py", "download_data.sh", "download_data.ps1"):
        assert (REPO_ROOT / "scripts" / script_name).is_file()

    sh_bytes = (REPO_ROOT / "scripts" / "download_data.sh").read_bytes()
    assert b"\r" not in sh_bytes

    makefile_text = (REPO_ROOT / "Makefile").read_text("utf-8")
    assert "download-data:" in makefile_text
    assert "seed-data-synthetic:" in makefile_text
