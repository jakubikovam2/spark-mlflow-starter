"""Employee-day features shared by Feast, training and scoring."""

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
CATEGORIES = ["department", "seniority_level", "work_mode"]
COUNTS = ["overtime_days_7d", "weekend_work_days_30d"]
NUMERIC = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "avg_billable_ratio_30d",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
FEATURES = CATEGORIES + COUNTS + NUMERIC

employee = Entity(name="emp_id", join_keys=["emp_id"], value_type=ValueType.STRING)


def definitions(path=OFFLINE_FEATURES_URI):
    source = FileSource(
        path=path,
        timestamp_field="event_timestamp",
        created_timestamp_column="created_timestamp",
        s3_endpoint_override=S3_ENDPOINT_URL,
    )
    view = FeatureView(
        name="employee_churn_features",
        entities=[employee],
        ttl=timedelta(days=365),
        online=True,
        source=source,
        schema=(
            [Field(name=name, dtype=String) for name in CATEGORIES]
            + [Field(name=name, dtype=Int64) for name in COUNTS]
            + [Field(name=name, dtype=Float64) for name in NUMERIC]
        ),
    )
    return source, view


source, view = definitions()


def rolling_features(frame):
    """Use only the current and preceding daily observations of each employee."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    timeline = Window.partitionBy("emp_id").orderBy("event_timestamp")
    week = timeline.rowsBetween(-6, 0)
    month = timeline.rowsBetween(-29, 0)
    return frame.withColumns(
        {
            "avg_daily_hours_7d": F.avg("daily_hours").over(week),
            "avg_daily_hours_30d": F.avg("daily_hours").over(month),
            "overtime_days_7d": F.sum((F.col("daily_hours") > 9).cast("int")).over(week),
            "weekend_work_days_30d": F.sum("is_weekend_work").over(month),
            "avg_billable_ratio_30d": F.avg("billable_ratio").over(month),
        }
    )
