"""Unit tests for Milestone 4: Evidently drift monitoring, Pushgateway, and Postgres logging."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
)

drift_mod = importlib.import_module("src.04_drift_monitoring")


def _make_sample_df(
    n: int = 400,
    seed: int = 42,
    hours_multiplier: float = 1.0,
    enps_null_rate: float = 0.0,
    pred_shift: float = 0.0,
    include_pred: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    enps = rng.integers(0, 11, size=n).astype(float)
    if enps_null_rate > 0.0:
        mask = rng.random(n) < enps_null_rate
        enps[mask] = np.nan

    data: dict[str, object] = {
        "emp_id": [f"EMP_{i:04d}" for i in range(n)],
        "daily_hours": np.clip(rng.normal(7.5, 1.5, size=n) * hours_multiplier, 0.0, 20.0),
        "enps_score": enps,
        "compa_ratio": rng.normal(1.0, 0.1, size=n),
        "tenure_years": rng.uniform(0.5, 8.0, size=n),
        "months_since_promotion": rng.uniform(1.0, 48.0, size=n),
        "distance_km": rng.uniform(1.0, 50.0, size=n),
        "billable_ratio": rng.uniform(0.4, 1.0, size=n),
        "work_life_balance": rng.integers(1, 6, size=n).astype(float),
        "compensation_fairness": rng.integers(1, 6, size=n).astype(float),
        "manager_support": rng.integers(1, 6, size=n).astype(float),
        "career_growth": rng.integers(1, 6, size=n).astype(float),
    }
    if include_pred:
        data["prediction_proba"] = np.clip(rng.normal(0.10 + pred_shift, 0.04, size=n), 0.0, 1.0)
    return pd.DataFrame(data)


def test_evaluate_drift_healthy_batch_is_stable(tmp_path: Path) -> None:
    ref_df = _make_sample_df(seed=1, include_pred=True)
    curr_df = _make_sample_df(seed=2, include_pred=True)
    html_path = tmp_path / "drift_T1_normal.html"

    summary = drift_mod.evaluate_drift(
        ref_df=ref_df,
        curr_df=curr_df,
        batch_name="T1_normal",
        html_report_path=html_path,
    )

    assert summary.dataset_drift_detected is False
    assert summary.feature_psi["daily_hours"] < 0.2
    assert summary.enps_missing_ratio == 0.0
    assert summary.prediction_drift_score < 0.2
    assert html_path.is_file()
    assert html_path.stat().st_size > 1_000


def test_evaluate_drift_detects_t2_covariate_shift_and_enps_nulls(tmp_path: Path) -> None:
    ref_df = _make_sample_df(seed=10, include_pred=False)
    curr_df = _make_sample_df(
        seed=20,
        hours_multiplier=1.40,
        enps_null_rate=0.15,
        pred_shift=0.25,
        include_pred=True,
    )
    html_path = tmp_path / "drift_T2_drift.html"

    summary = drift_mod.evaluate_drift(
        ref_df=ref_df,
        curr_df=curr_df,
        batch_name="T2_drift",
        html_report_path=html_path,
    )

    assert summary.dataset_drift_detected is True
    assert summary.feature_psi["daily_hours"] > 0.5
    assert 0.08 <= summary.enps_missing_ratio <= 0.25
    assert summary.prediction_drift_score == 0.0  # absent in reference
    assert summary.mean_predicted_prob > 0.25
    assert html_path.is_file()


def test_build_prometheus_registry_exposes_all_grafana_metrics() -> None:
    ref_df = _make_sample_df(seed=1, include_pred=True)
    curr_df = _make_sample_df(
        seed=3, hours_multiplier=1.40, enps_null_rate=0.15, pred_shift=0.20, include_pred=True
    )
    summary = drift_mod.evaluate_drift(ref_df=ref_df, curr_df=curr_df, batch_name="T2_drift")
    registry = drift_mod.build_prometheus_registry(summary)

    assert registry.get_sample_value(METRIC_DATASET_DRIFT_DETECTED) == 1.0
    assert registry.get_sample_value(METRIC_DATASET_DRIFT_SHARE) == summary.drifted_features_share
    assert (
        registry.get_sample_value(METRIC_PREDICTION_DRIFT_SCORE) == summary.prediction_drift_score
    )
    assert registry.get_sample_value(METRIC_MEAN_PREDICTED_PROB) == summary.mean_predicted_prob
    assert (
        registry.get_sample_value(METRIC_DATA_DRIFT_PSI, {"feature": "daily_hours"})
        == summary.feature_psi["daily_hours"]
    )
    assert (
        registry.get_sample_value(METRIC_MISSING_VALUE_RATIO, {"feature": "enps_score"})
        == summary.enps_missing_ratio
    )


def test_run_publishes_to_pushgateway_and_postgres(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.parquet"
    curr_path = tmp_path / "curr.parquet"
    html_path = tmp_path / "reports" / "drift_T2_drift.html"

    _make_sample_df(seed=7, include_pred=False).to_parquet(ref_path, index=False)
    curr_df = _make_sample_df(seed=8, hours_multiplier=1.40, enps_null_rate=0.15, include_pred=True)
    curr_df["model_version"] = "3"
    curr_df.to_parquet(curr_path, index=False)

    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    with (
        patch.object(drift_mod, "push_to_gateway") as mock_push,
        patch.object(drift_mod.psycopg2, "connect", return_value=mock_conn) as mock_connect,
    ):
        summary = drift_mod.run(
            reference_path=ref_path,
            current_path=curr_path,
            batch_name="T2_drift",
            html_report_path=html_path,
        )

    assert summary.dataset_drift_detected is True
    assert summary.model_version == "3"
    assert html_path.is_file()

    mock_push.assert_called_once()
    push_kwargs = mock_push.call_args.kwargs
    assert push_kwargs["job"] == PUSHGATEWAY_JOB_NAME
    assert push_kwargs["grouping_key"] == {"batch": "T2_drift"}

    mock_connect.assert_called_once()
    mock_cursor.execute.assert_called_once()
    sql_text, sql_params = mock_cursor.execute.call_args.args
    assert "INSERT INTO drift_runs" in sql_text
    assert sql_params[0] == "T2_drift"
    assert sql_params[2] == "3"
    assert sql_params[3] is True
    mock_conn.commit.assert_called_once()
