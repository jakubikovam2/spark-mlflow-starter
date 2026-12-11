"""Unit tests for Milestone 3: decoupled batch inference via MLflow @champion."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

infer_mod = importlib.import_module("src.03_batch_inference")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_batch_df(
    n_employees: int = 5, n_days: int = 10, enps_null_rate: float = 0.0
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    dates = pd.date_range("2026-07-01", periods=n_days, freq="D", tz="UTC")
    for e_idx in range(n_employees):
        emp_id = f"EMP_{e_idx + 1:04d}"
        for d_idx, ts in enumerate(dates):
            daily_hours = 10.0 if (d_idx % 3 == 0) else 7.0
            enps = np.nan if (enps_null_rate > 0 and rng.random() < enps_null_rate) else 6.0
            rows.append(
                {
                    "emp_id": emp_id,
                    "event_timestamp": ts,
                    "department": "Engineering",
                    "seniority_level": "Senior",
                    "work_mode": "Hybrid",
                    "hourly_rate_eur": 55.0,
                    "compa_ratio": 1.0,
                    "tenure_years": 3.5,
                    "months_since_promotion": 18.0,
                    "distance_km": 12.0,
                    "daily_hours": daily_hours,
                    "is_weekend_work": int(d_idx in (5, 6)),
                    "billable_ratio": 0.8,
                    "enps_score": enps,
                    "work_life_balance": 3.0,
                    "compensation_fairness": 3.0,
                    "manager_support": 3.0,
                    "career_growth": 3.0,
                }
            )
    return pd.DataFrame(rows)


def _build_mock_pyfunc_model(train_df: pd.DataFrame, feature_cols: list[str]) -> SimpleNamespace:
    num_cols = [c for c in feature_cols if c not in ("department", "seniority_level", "work_mode")]
    cat_cols = [c for c in feature_cols if c in ("department", "seniority_level", "work_mode")]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    clf = Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=200))])
    y = (np.arange(len(train_df)) % 5 == 0).astype(int)
    clf.fit(train_df[feature_cols], y)

    schema_inputs = [SimpleNamespace(name=col) for col in feature_cols]
    metadata = SimpleNamespace(get_input_schema=lambda: SimpleNamespace(inputs=schema_inputs))
    return SimpleNamespace(
        metadata=metadata,
        _model_impl=SimpleNamespace(sklearn_model=clf),
        predict=clf.predict,
    )


def test_batch_inference_is_decoupled_from_training_module() -> None:
    source = (REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "02_train_model" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "02_train_model" not in node.module


def test_compute_rolling_features_matches_expected_windows() -> None:
    df = _make_batch_df(n_employees=2, n_days=10)
    enriched = infer_mod.compute_rolling_features(df)

    assert len(enriched) == len(df)
    for col in (
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
    ):
        assert col in enriched.columns
        assert enriched[col].isna().sum() == 0

    emp1 = enriched[enriched["emp_id"] == "EMP_0001"].reset_index(drop=True)
    # Day 0: hours=10.0 (> 9.0) -> 7d avg = 10.0, overtime_days_7d = 1
    assert emp1.loc[0, "avg_daily_hours_7d"] == 10.0
    assert emp1.loc[0, "overtime_days_7d"] == 1.0
    # Day 6 (7-day window days 0..6): days 0,3,6 have 10.0 (3 overtime days), days 1,2,4,5 have 7.0
    assert emp1.loc[6, "overtime_days_7d"] == 3.0
    assert emp1.loc[6, "weekend_work_days_30d"] == 2.0


def test_run_scores_t2_with_enps_nulls_without_crashing_and_preserves_raw_nulls(
    tmp_path: Path,
) -> None:
    train_df = infer_mod.compute_rolling_features(_make_batch_df(n_employees=4, n_days=10))
    feature_cols = [
        "department",
        "seniority_level",
        "work_mode",
        "daily_hours",
        "enps_score",
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
    ]
    mock_model = _build_mock_pyfunc_model(train_df, feature_cols)

    t2_df = _make_batch_df(n_employees=4, n_days=10, enps_null_rate=0.25)
    expected_nulls = int(t2_df["enps_score"].isna().sum())
    assert expected_nulls > 0

    in_path = tmp_path / "raw_T2_prod_drift.parquet"
    out_path = tmp_path / "predictions_T2_drift.parquet"
    t2_df.to_parquet(in_path, index=False)

    with (
        patch.object(infer_mod.mlflow.pyfunc, "load_model", return_value=mock_model) as mock_load,
        patch.object(infer_mod, "resolve_model_version", return_value="2"),
    ):
        scored = infer_mod.run(
            input_path=in_path,
            output_path=out_path,
            batch_name="T2_drift",
            model_uri="models:/corptech_employee_churn@champion",
        )

    mock_load.assert_called_once_with("models:/corptech_employee_churn@champion")
    assert out_path.is_file()
    loaded = pd.read_parquet(out_path)
    assert len(loaded) == len(t2_df)
    assert len(scored) == len(t2_df)
    assert loaded["prediction"].isna().sum() == 0
    assert loaded["prediction_proba"].isna().sum() == 0
    assert set(loaded["prediction"].unique()).issubset({0, 1})
    assert ((loaded["prediction_proba"] >= 0.0) & (loaded["prediction_proba"] <= 1.0)).all()
    assert loaded["batch_name"].iloc[0] == "T2_drift"
    assert loaded["model_uri"].iloc[0] == "models:/corptech_employee_churn@champion"
    assert loaded["model_version"].iloc[0] == "2"
    # Raw enps_score NULLs MUST be preserved for Milestone 4 DQ monitoring!
    assert int(loaded["enps_score"].isna().sum()) == expected_nulls
