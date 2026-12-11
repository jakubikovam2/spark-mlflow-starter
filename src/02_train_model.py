"""Compare temporal churn models and promote only a strict improvement in profit."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import FixedThresholdClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_repo.features import CATEGORIES, COUNTS, FEATURES, NUMERIC, view
from src.common.config import Settings

TARGET = "churned_within_30d"
RETENTION_SAVINGS_EUR = 13_000.0
INTERVENTION_COST_EUR = 2_000.0
# Break-even probability for unweighted models, fixed before seeing validation labels.
THRESHOLD = INTERVENTION_COST_EUR / (INTERVENTION_COST_EUR + RETENTION_SAVINGS_EUR)


def temporal_split(entity_input, feast_repo, cutoff_date):
    keys = ["emp_id", "event_timestamp"]
    spine = pd.read_parquet(entity_input, columns=[*keys, TARGET])
    store = FeatureStore(repo_path=str(feast_repo))
    # Bound the intermediate employee/date matches in Feast's file store.
    parts = []
    batch_size = 1500
    for start in range(0, len(spine), batch_size):
        part = store.get_historical_features(
            entity_df=spine.iloc[start : start + batch_size].reset_index(drop=True),
            features=[f"{view.name}:{name}" for name in FEATURES],
        ).to_df()
        parts.append(part)
        if start % 30000 == 0:
            print(f"Feast join: {start + len(part)}/{len(spine)}")
    data = pd.concat(parts, ignore_index=True)
    pd.testing.assert_frame_equal(
        spine.set_index(keys).sort_index(),
        data.set_index(keys)[[TARGET]].sort_index(),
        check_dtype=False,
        check_index_type=False,
    )
    if data["avg_daily_hours_7d"].isna().any():
        raise ValueError("Missing historical feature rows")
    before = data.event_timestamp < pd.Timestamp(cutoff_date, tz="UTC")
    train, valid = data[before], data[~before]
    for name, split in [("train", train), ("validation", valid)]:
        print(name, len(split), "positives", split[TARGET].sum())
    return train, valid


def candidates():
    from lightgbm import LGBMClassifier

    return {
        "LogisticRegression": LogisticRegression(max_iter=500),
        "LightGBM": LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=150,
            random_state=42,
            n_jobs=2,
            verbosity=-1,
            importance_type="gain",
        ),
    }


def experiment(name, estimator, train, valid, cutoff_date):
    import matplotlib.pyplot as plt
    import mlflow
    from mlflow.models import infer_signature

    transform = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                COUNTS + NUMERIC,
            ),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = make_pipeline(transform, FixedThresholdClassifier(estimator, threshold=THRESHOLD))
    x, y = valid[FEATURES], valid[TARGET]
    with mlflow.start_run(run_name=name) as run:
        model.fit(train[FEATURES], train[TARGET])
        proba = model.predict_proba(x)[:, 1]
        pred = model.predict(x)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        metrics = {
            "roc_auc": roc_auc_score(y, proba),
            "f1": f1_score(y, pred),
            "business_profit_eur": tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR,
            "tp": tp,
            "fp": fp,
        }
        print(name, metrics)
        mlflow.log_params(
            {
                **estimator.get_params(),
                "features": FEATURES,
                "cutoff_date": cutoff_date,
                "threshold": THRESHOLD,
                "family": name,
            }
        )
        mlflow.log_metrics(metrics)
        fitted = model[-1].estimator_
        weights = (
            np.abs(fitted.coef_[0]) if hasattr(fitted, "coef_") else fitted.feature_importances_
        )
        importance = pd.Series(weights, index=transform.get_feature_names_out()).nlargest(15)
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        importance.sort_values().plot.barh(ax=ax, title=name, color="#247878")
        ax.set_xlabel("Absolute coefficient" if hasattr(fitted, "coef_") else "Split gain")
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            # Only load these pipelines from the project's trusted local registry.
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            signature=infer_signature(x, pred),
            pip_requirements=[
                f"{pkg}=={version(pkg)}"
                for pkg in ("scikit-learn", "lightgbm", "pandas", "numpy", "cloudpickle")
            ],
        )
        return {**metrics, "family": name, "uri": info.model_uri, "run_id": run.info.run_id}


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    train, valid = temporal_split(entity_input, feast_repo, cutoff_date)
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    results = [
        experiment(name, estimator, train, valid, cutoff_date)
        for name, estimator in candidates().items()
    ]
    best = max(results, key=lambda row: row["business_profit_eur"])
    client = MlflowClient()
    try:
        current = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
    else:
        previous = client.get_run(current.run_id).data.metrics["business_profit_eur"]
        if best["business_profit_eur"] <= previous:
            print(f"Keeping version {current.version} with EUR {previous:,.0f}")
            return
    version = mlflow.register_model(best["uri"], model_name)
    client.set_registered_model_alias(model_name, champion_alias, version.version)
    print(f"Promoted {best['family']} to {model_name}@{champion_alias} v{version.version}")


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )
