"""Build the offline employee table, then verify Feast historical and online reads."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import boto3
import pandas as pd
from feast import FeatureStore
from pyspark.sql import functions as F

from feature_repo.features import (
    FEATURES,
    OFFLINE_FEATURES_URI,
    S3_ENDPOINT_URL,
    definitions,
    employee,
    rolling_features,
)
from src.common.spark_session import get_spark_session


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    spark = get_spark_session(
        "employee-features",
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        table = rolling_features(spark.read.parquet(str(input_path))).select(
            "emp_id", "event_timestamp", *FEATURES, F.current_timestamp().alias("created_timestamp")
        )
        with TemporaryDirectory() as tmp:
            # Feast's file source reads one object, whereas Spark writes a directory.
            table.coalesce(1).write.parquet(f"{tmp}/features")
            part = next(Path(tmp).glob("features/part-*.parquet"))
            checks = pd.read_parquet(
                part, columns=["emp_id", "event_timestamp", "avg_daily_hours_7d"]
            )
            dest = urlparse(output_uri)
            if dest.scheme != "s3":
                raise ValueError("Expected an s3:// output URI")
            boto3.client("s3", endpoint_url=S3_ENDPOINT_URL).upload_file(
                str(part), dest.netloc, dest.path.lstrip("/")
            )
            print(f"Wrote {len(checks)} rows to {output_uri}")
    finally:
        spark.stop()
    if skip_materialize:
        return

    sync(feast_repo, output_uri, checks)


def sync(feast_repo, output_uri, checks):
    store = FeatureStore(repo_path=str(feast_repo))
    source, view = definitions(output_uri)
    store.apply([employee, source, view])
    dates = checks.event_timestamp
    store.materialize(
        start_date=dates.min().to_pydatetime(),
        end_date=dates.max().to_pydatetime() + timedelta(seconds=1),
        feature_views=[view.name],
    )
    key = ["emp_id", "event_timestamp"]
    sample = checks.sort_values(key).iloc[[0, 6, 30, -1]]
    refs = [f"{view.name}:avg_daily_hours_7d"]
    historical = store.get_historical_features(entity_df=sample[key].copy(), features=refs).to_df()
    pd.testing.assert_frame_equal(
        historical.set_index(key).sort_index(),
        sample.set_index(key).sort_index(),
        check_dtype=False,
        check_index_type=False,
        check_exact=False,
    )
    latest = checks.loc[dates == dates.max()].sort_values("emp_id").iloc[0]
    online = store.get_online_features(
        features=refs, entity_rows=[{"emp_id": latest.emp_id}]
    ).to_dict()
    if online["avg_daily_hours_7d"][0] != latest.avg_daily_hours_7d:
        raise ValueError("Redis value differs from latest offline feature")
    print("Historical sample matches Spark. Latest Redis values:", online)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
