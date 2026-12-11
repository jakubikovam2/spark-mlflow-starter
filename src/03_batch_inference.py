"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

Completely decoupled from `02_train_model.py`:
1. Reads an unlabeled production batch (`raw_T1_prod_normal.parquet` or
   `raw_T2_prod_drift.parquet`).
2. Computes leak-free rolling behavioral features per `emp_id` ordered by
   `event_timestamp` (`7d` and `30d` windows matching Milestone 1).
3. Loads the active production model strictly by MLflow Model Registry URI
   (`models:/corptech_employee_churn@champion` by default) and aligns inference
   features to the registered model signature.
4. Produces `prediction` (`0`/`1`) and `prediction_proba` (`0.0 <= p <= 1.0`)
   alongside `batch_name`, `model_uri`, `model_version`, and all original monitored
   input columns (preserving raw NULLs such as `enps_score` in `T2_drift` so
   Milestone 4 drift monitoring can detect upstream data-quality regressions).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.common.config import Settings

LOGGER = logging.getLogger(__name__)

# Default feature set used when a loaded model does not expose an explicit MLflow input schema.
DEFAULT_INFERENCE_FEATURES: tuple[str, ...] = (
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
)


def compute_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free 7d/30d behavioral rolling features per employee.

    Matches Milestone 1 PySpark window definitions (`rowsBetween(-6, 0)` and
    `rowsBetween(-29, 0)` partitioned by `emp_id`, ordered by `event_timestamp`)
    while preserving the input row order and all raw monitored columns.
    """
    enriched = df.copy()
    enriched["_orig_order"] = np.arange(len(enriched))
    enriched = enriched.sort_values(["emp_id", "event_timestamp"], kind="mergesort")

    overtime_flag = (enriched["daily_hours"].fillna(0.0) > 9.0).astype(float)
    enriched["_overtime_flag"] = overtime_flag

    grouped = enriched.groupby("emp_id", sort=False)

    enriched["avg_daily_hours_7d"] = (
        grouped["daily_hours"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
        .astype(float)
    )
    enriched["avg_daily_hours_30d"] = (
        grouped["daily_hours"]
        .transform(lambda s: s.rolling(window=30, min_periods=1).mean())
        .astype(float)
    )
    enriched["overtime_days_7d"] = (
        grouped["_overtime_flag"]
        .transform(lambda s: s.rolling(window=7, min_periods=1).sum())
        .astype(float)
    )
    enriched["weekend_work_days_30d"] = (
        grouped["is_weekend_work"]
        .transform(lambda s: s.rolling(window=30, min_periods=1).sum())
        .astype(float)
    )
    enriched["avg_billable_ratio_30d"] = (
        grouped["billable_ratio"]
        .transform(lambda s: s.rolling(window=30, min_periods=1).mean())
        .astype(float)
    )

    enriched = (
        enriched.sort_values("_orig_order", kind="mergesort")
        .drop(columns=["_orig_order", "_overtime_flag"])
        .reset_index(drop=True)
    )
    return enriched


def resolve_model_version(model_uri: str, tracking_uri: str) -> str:
    """Resolve the numeric model version from an MLflow Registry URI when possible."""
    if not model_uri.startswith("models:/"):
        return "unknown"

    spec = model_uri.removeprefix("models:/")
    if "@" in spec:
        model_name, alias = spec.split("@", 1)
        try:
            client = MlflowClient(tracking_uri=tracking_uri)
            mv = client.get_model_version_by_alias(model_name, alias)
            return str(mv.version)
        except Exception:
            LOGGER.debug("Could not resolve version for %s from MLflow Registry.", model_uri)
            return "unknown"

    parts = spec.split("/")
    if len(parts) >= 2 and parts[1].isdigit():
        return parts[1]
    return "unknown"


def _extract_expected_columns(pyfunc_model: Any, available_columns: list[str]) -> list[str]:
    """Read required feature columns from MLflow signature, or fall back to defaults."""
    metadata = getattr(pyfunc_model, "metadata", None)
    if metadata is not None:
        input_schema = metadata.get_input_schema()
        if input_schema is not None:
            schema_cols = [col.name for col in input_schema.inputs if col.name]
            if schema_cols:
                missing = [col for col in schema_cols if col not in available_columns]
                if missing:
                    raise ValueError(
                        f"Input batch is missing columns required by model signature: {missing}"
                    )
                return schema_cols

    return [col for col in DEFAULT_INFERENCE_FEATURES if col in available_columns]


def _unwrap_native_estimator(pyfunc_model: Any) -> Any | None:
    """Return an underlying sklearn/lightgbm estimator if exposed by the pyfunc wrapper."""
    impl = getattr(pyfunc_model, "_model_impl", None)
    if impl is None:
        return None
    for attr in ("sklearn_model", "lgb_model", "python_model"):
        candidate = getattr(impl, attr, None)
        if candidate is not None and hasattr(candidate, "predict_proba"):
            return candidate
    if hasattr(impl, "predict_proba"):
        return impl
    return None


def _impute_numeric_fallback(x_df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute numeric NaNs on a copy only when a model lacks an internal imputer."""
    imputed = x_df.copy()
    for col in imputed.select_dtypes(include=[np.number]).columns:
        if imputed[col].isna().any():
            median = imputed[col].median()
            imputed[col] = imputed[col].fillna(0.0 if pd.isna(median) else float(median))
    return imputed


def score_dataframe(
    enriched_df: pd.DataFrame,
    pyfunc_model: Any,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `(prediction, prediction_proba)` arrays using the loaded MLflow model."""
    feature_cols = _extract_expected_columns(pyfunc_model, list(enriched_df.columns))
    x_infer = enriched_df[feature_cols].copy()

    native = _unwrap_native_estimator(pyfunc_model)
    if native is not None:
        try:
            raw_proba = np.asarray(native.predict_proba(x_infer), dtype=float)
        except ValueError:
            LOGGER.warning(
                "Model predict_proba rejected NaNs; applying median fallback on inference copy."
            )
            x_infer = _impute_numeric_fallback(x_infer)
            raw_proba = np.asarray(native.predict_proba(x_infer), dtype=float)
        proba = raw_proba[:, 1] if raw_proba.ndim == 2 and raw_proba.shape[1] >= 2 else raw_proba
        proba = np.clip(np.ravel(proba), 0.0, 1.0)
        # Respect the decision threshold fitted into the registered pipeline.
        if hasattr(native, "predict"):
            preds = np.asarray(native.predict(x_infer), dtype=np.int32).ravel()
        else:
            preds = (proba >= threshold).astype(np.int32)
        return preds, proba

    try:
        raw_out = np.asarray(pyfunc_model.predict(x_infer))
    except ValueError:
        LOGGER.warning("Model predict rejected NaNs; applying median fallback on inference copy.")
        raw_out = np.asarray(pyfunc_model.predict(_impute_numeric_fallback(x_infer)))

    if raw_out.ndim == 2 and raw_out.shape[1] >= 2:
        proba = np.clip(raw_out[:, 1].astype(float), 0.0, 1.0)
        preds = (proba >= threshold).astype(np.int32)
    elif np.issubdtype(raw_out.dtype, np.floating):
        proba = np.clip(np.ravel(raw_out).astype(float), 0.0, 1.0)
        preds = (proba >= threshold).astype(np.int32)
    else:
        preds = np.ravel(raw_out).astype(np.int32)
        proba = np.clip(preds.astype(float), 0.0, 1.0)

    return preds, proba


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> pd.DataFrame:
    """Score a production batch using the @champion model from MLflow Registry."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    LOGGER.info("Reading batch %s from %s", batch_name, input_path)
    raw_df = pd.read_parquet(input_path)
    enriched_df = compute_rolling_features(raw_df)

    LOGGER.info("Loading model strictly from MLflow Registry URI: %s", model_uri)
    model_version = resolve_model_version(model_uri, settings.mlflow_tracking_uri)
    pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    if model_version != resolve_model_version(model_uri, settings.mlflow_tracking_uri):
        raise RuntimeError("Model alias changed while loading. Retry the batch.")

    preds, proba = score_dataframe(enriched_df, pyfunc_model)
    if np.isnan(proba).any() or np.isnan(preds).any():
        raise ValueError(f"Inference produced NaN predictions for batch {batch_name}.")

    scored_df = enriched_df.copy()
    scored_df["prediction"] = preds.astype(np.int32)
    scored_df["prediction_proba"] = proba.astype(np.float64)
    scored_df["batch_name"] = batch_name
    scored_df["model_uri"] = model_uri
    scored_df["model_version"] = model_version

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(output_path, index=False)

    print(
        f"[{batch_name}] scored {len(scored_df):,} rows with {model_uri} (v{model_version}) | "
        f"positive_rate={scored_df['prediction'].mean():.4f} | "
        f"mean_proba={scored_df['prediction_proba'].mean():.4f} | "
        f"output={output_path}"
    )
    return scored_df


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
