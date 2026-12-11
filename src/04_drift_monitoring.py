"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

Compares a reference dataset (e.g. `data/raw_T0_train.parquet` or scored T0) against a
production batch (e.g. `data/predictions_T1_normal.parquet` or
`data/predictions_T2_drift.parquet`), generates an interactive Evidently HTML report,
publishes gauges to Prometheus Pushgateway, and logs a run summary row to PostgreSQL
(`mlops_monitoring.drift_runs`) for Grafana alerting and history tracking.
"""

from __future__ import annotations

import argparse
import logging
import math
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import psycopg2
from evidently import Report
from evidently.metrics import MissingValueCount, ValueDrift
from evidently.presets import DataDriftPreset
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

LOGGER = logging.getLogger(__name__)

# All 16 raw CorpTech input features (matches docs/SANITY_CHECKS.md).
MONITORED_FEATURES: tuple[str, ...] = (
    "daily_hours",
    "enps_score",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "billable_ratio",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
    "hourly_rate_eur",
    "is_weekend_work",
    "department",
    "seniority_level",
    "work_mode",
)

# Features that naturally grow monotonically with calendar date across T0 -> T1 -> T2.
# Their PSI is still published to Prometheus for observability, but severe-covariate-shift
# alerting focuses on non-calendar behavioral/HR/survey signals.
CALENDAR_AGING_FEATURES: frozenset[str] = frozenset({"tenure_years", "months_since_promotion"})

DRIFT_SHARE_THRESHOLD = 0.30
PREDICTION_PSI_THRESHOLD = 0.20
SEVERE_FEATURE_PSI_THRESHOLD = 0.25


@dataclass(frozen=True)
class DriftSummary:
    """Structured drift and data-quality summary for one evaluated batch."""

    batch_name: str
    model_name: str
    model_version: str
    dataset_drift_detected: bool
    drifted_features_share: float
    max_feature_psi: float
    prediction_drift_score: float
    enps_missing_ratio: float
    daily_hours_mean: float
    mean_predicted_prob: float
    feature_psi: dict[str, float]
    missing_ratios: dict[str, float]
    report_path: str | None


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert numeric values (including numpy scalars) to finite Python floats."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def resolve_model_version(curr_df: pd.DataFrame, settings: Settings) -> str:
    """Determine the scored model version from batch metadata or MLflow Registry."""
    if "model_version" in curr_df.columns:
        non_null = curr_df["model_version"].dropna()
        if not non_null.empty:
            return str(non_null.iloc[0])

    parsed = urlparse(settings.mlflow_tracking_uri)
    if parsed.hostname:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            with socket.create_connection((parsed.hostname, port), timeout=2):
                pass
        except OSError:
            LOGGER.debug(
                "MLflow tracking server unreachable at %s:%s; using 'unknown'.",
                parsed.hostname,
                port,
            )
            return "unknown"

    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        mv = client.get_model_version_by_alias(
            settings.mlflow_model_name,
            settings.mlflow_champion_alias,
        )
        return str(mv.version)
    except Exception:
        LOGGER.debug("Could not resolve @champion version from MLflow; using 'unknown'.")
        return "unknown"


def evaluate_drift(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    batch_name: str,
    model_name: str = "corptech_employee_churn",
    model_version: str = "unknown",
    html_report_path: Path | None = None,
) -> DriftSummary:
    """Run Evidently 0.7 PSI & missing-value analysis and extract structured metrics."""
    monitored_cols = [
        col for col in MONITORED_FEATURES if col in ref_df.columns and col in curr_df.columns
    ]
    if not monitored_cols:
        raise ValueError(
            "No overlapping monitored feature columns found between reference and current datasets."
        )

    has_pred_in_both = (
        "prediction_proba" in ref_df.columns and "prediction_proba" in curr_df.columns
    )
    eval_cols = list(monitored_cols)
    if has_pred_in_both:
        eval_cols.append("prediction_proba")

    metrics_list: list[Any] = [
        DataDriftPreset(columns=monitored_cols, method="psi", drift_share=DRIFT_SHARE_THRESHOLD)
    ]
    if has_pred_in_both:
        metrics_list.append(
            ValueDrift(column="prediction_proba", method="psi", threshold=PREDICTION_PSI_THRESHOLD)
        )
    if "enps_score" in eval_cols:
        metrics_list.append(MissingValueCount(column="enps_score"))

    report = Report(metrics_list, include_tests=True)
    snapshot = report.run(
        reference_data=ref_df[eval_cols],
        current_data=curr_df[eval_cols],
    )

    saved_report_path: str | None = None
    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))
        saved_report_path = str(html_report_path)

    result = snapshot.dict()

    drifted_features_share = 0.0
    feature_psi: dict[str, float] = {}
    prediction_drift_score = 0.0

    for metric in result.get("metrics", []):
        config = metric.get("config", {})
        metric_type = str(config.get("type", ""))
        value = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drifted_features_share = _safe_float(value.get("share"), 0.0)
        elif metric_type.endswith("ValueDrift"):
            col_name = str(config.get("column", ""))
            psi_score = _safe_float(value, 0.0)
            if col_name == "prediction_proba":
                prediction_drift_score = psi_score
            elif col_name in monitored_cols:
                feature_psi[col_name] = psi_score

    missing_ratios = {col: _safe_float(curr_df[col].isna().mean(), 0.0) for col in monitored_cols}
    enps_missing_ratio = missing_ratios.get("enps_score", 0.0)
    daily_hours_mean = (
        _safe_float(curr_df["daily_hours"].mean(), 0.0) if "daily_hours" in curr_df.columns else 0.0
    )
    mean_predicted_prob = (
        _safe_float(curr_df["prediction_proba"].mean(), 0.0)
        if "prediction_proba" in curr_df.columns
        else 0.0
    )

    max_feature_psi = max(feature_psi.values(), default=0.0)
    max_behavioral_psi = max(
        (psi for col, psi in feature_psi.items() if col not in CALENDAR_AGING_FEATURES),
        default=0.0,
    )

    dataset_drift_detected = bool(
        drifted_features_share >= DRIFT_SHARE_THRESHOLD
        or prediction_drift_score >= PREDICTION_PSI_THRESHOLD
        or max_behavioral_psi >= SEVERE_FEATURE_PSI_THRESHOLD
    )

    return DriftSummary(
        batch_name=batch_name,
        model_name=model_name,
        model_version=model_version,
        dataset_drift_detected=dataset_drift_detected,
        drifted_features_share=drifted_features_share,
        max_feature_psi=max_feature_psi,
        prediction_drift_score=prediction_drift_score,
        enps_missing_ratio=enps_missing_ratio,
        daily_hours_mean=daily_hours_mean,
        mean_predicted_prob=mean_predicted_prob,
        feature_psi=feature_psi,
        missing_ratios=missing_ratios,
        report_path=saved_report_path,
    )


def build_prometheus_registry(summary: DriftSummary) -> CollectorRegistry:
    """Populate a Prometheus CollectorRegistry with all Grafana-expected gauges."""
    registry = CollectorRegistry()

    g_drift_detected = Gauge(
        METRIC_DATASET_DRIFT_DETECTED,
        "1.0 when dataset or prediction drift exceeds threshold, else 0.0.",
        registry=registry,
    )
    g_drift_detected.set(1.0 if summary.dataset_drift_detected else 0.0)

    g_drift_share = Gauge(
        METRIC_DATASET_DRIFT_SHARE,
        "Share of monitored columns exhibiting drift (0.0-1.0).",
        registry=registry,
    )
    g_drift_share.set(summary.drifted_features_share)

    g_pred_drift = Gauge(
        METRIC_PREDICTION_DRIFT_SCORE,
        "PSI drift score on prediction_proba.",
        registry=registry,
    )
    g_pred_drift.set(summary.prediction_drift_score)

    g_mean_prob = Gauge(
        METRIC_MEAN_PREDICTED_PROB,
        "Mean predicted 30-day churn probability for the batch.",
        registry=registry,
    )
    g_mean_prob.set(summary.mean_predicted_prob)

    g_feature_psi = Gauge(
        METRIC_DATA_DRIFT_PSI,
        "Per-feature Population Stability Index (PSI) relative to T0 reference.",
        labelnames=["feature"],
        registry=registry,
    )
    for feature, psi in summary.feature_psi.items():
        g_feature_psi.labels(feature=feature).set(psi)

    g_missing_ratio = Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Share of missing (NULL/NaN) values per monitored feature (0.0-1.0).",
        labelnames=["feature"],
        registry=registry,
    )
    for feature, ratio in summary.missing_ratios.items():
        g_missing_ratio.labels(feature=feature).set(ratio)

    return registry


def push_metrics_to_pushgateway(summary: DriftSummary, settings: Settings) -> None:
    """Push drift gauges to Prometheus Pushgateway grouped by batch."""
    registry = build_prometheus_registry(summary)
    push_to_gateway(
        gateway=settings.pushgateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        registry=registry,
        grouping_key={"batch": summary.batch_name},
    )
    LOGGER.info(
        "Pushed metrics for batch=%s to Pushgateway (%s).",
        summary.batch_name,
        settings.pushgateway_url,
    )


def log_drift_run_to_postgres(summary: DriftSummary, settings: Settings) -> None:
    """Insert a drift evaluation audit row into Postgres `mlops_monitoring.drift_runs`."""
    insert_sql = """
        INSERT INTO drift_runs (
            batch_name,
            model_name,
            model_version,
            dataset_drift_detected,
            drifted_features_share,
            max_feature_psi,
            prediction_drift_score,
            enps_missing_ratio,
            daily_hours_mean,
            mean_predicted_prob,
            report_path
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
    """
    params = (
        summary.batch_name,
        summary.model_name,
        summary.model_version,
        summary.dataset_drift_detected,
        summary.drifted_features_share,
        summary.max_feature_psi,
        summary.prediction_drift_score,
        summary.enps_missing_ratio,
        summary.daily_hours_mean,
        summary.mean_predicted_prob,
        summary.report_path,
    )
    with psycopg2.connect(settings.monitoring_postgres_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(insert_sql, params)
        conn.commit()
    LOGGER.info("Logged drift_runs row for batch=%s to Postgres.", summary.batch_name)


def score_reference(reference: pd.DataFrame, settings: Settings, version: str) -> Any:
    """Score the T0 employee-days using the same immutable version as the batch."""
    import mlflow

    from feature_repo.features import OFFLINE_FEATURES_URI

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model = mlflow.sklearn.load_model(f"models:/{settings.mlflow_model_name}/{version}")
    keys = ["emp_id", "event_timestamp"]
    names = list(model.feature_names_in_)
    offline = pd.read_parquet(
        OFFLINE_FEATURES_URI,
        columns=keys + names,
        storage_options={"endpoint_url": settings.s3_endpoint_url},
    ).set_index(keys, verify_integrity=True)
    aligned = offline.loc[reference.set_index(keys).index]
    return model.predict_proba(aligned[names])[:, 1]


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> DriftSummary:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    settings = Settings.from_env()
    report_target = (
        html_report_path
        if html_report_path is not None
        else settings.reports_dir / f"drift_{batch_name}.html"
    )

    ref_df = pd.read_parquet(reference_path)
    curr_df = pd.read_parquet(current_path)
    model_version = resolve_model_version(curr_df, settings)
    if "batch_name" in curr_df and not curr_df["batch_name"].eq(batch_name).all():
        raise ValueError("Batch name does not match scored file")
    if (
        "prediction_proba" not in ref_df
        and "prediction_proba" in curr_df
        and "model_uri" in curr_df
        and model_version.isdigit()
    ):
        ref_df["prediction_proba"] = score_reference(ref_df, settings, model_version)

    summary = evaluate_drift(
        ref_df=ref_df,
        curr_df=curr_df,
        batch_name=batch_name,
        model_name=settings.mlflow_model_name,
        model_version=model_version,
        html_report_path=report_target,
    )

    push_metrics_to_pushgateway(summary, settings)
    log_drift_run_to_postgres(summary, settings)

    status = "DRIFT ALERT" if summary.dataset_drift_detected else "STABLE"
    print(
        f"[{summary.batch_name}] status={status} | "
        f"drift_share={summary.drifted_features_share:.3f} | "
        f"max_psi={summary.max_feature_psi:.4f} | "
        f"daily_hours_psi={summary.feature_psi.get('daily_hours', 0.0):.4f} | "
        f"pred_psi={summary.prediction_drift_score:.4f} | "
        f"enps_null={summary.enps_missing_ratio:.3f} | "
        f"report={summary.report_path}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
    )
