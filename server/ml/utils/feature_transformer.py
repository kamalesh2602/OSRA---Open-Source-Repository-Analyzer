"""Shared feature engineering for training and prediction.

The collector writes collection metadata (status/completeness/page counts and a
snapshot timestamp) alongside the repository data.  Those columns are audit
metadata, not model features, so :func:`drop_non_feature_columns` removes them
before the matrix is scaled or passed to a model.

Time-dependent features use a fixed reference timestamp instead of
``pd.Timestamp.now()``.  When a dataset contains ``snapshot_timestamp`` (the
fresh collector does), that snapshot is used.  Legacy datasets without a
snapshot fall back to :data:`DEFAULT_REFERENCE_TIMESTAMP`, which matches the
anchor used by ``ml/scripts/feature_experiments.py``.  This keeps rebuilt
feature matrices reproducible.
"""

from __future__ import annotations

import pandas as pd

# Fixed reconstruction anchor for datasets that predate snapshot metadata.
# See ml/scripts/feature_experiments.py for the rationale.
DEFAULT_REFERENCE_TIMESTAMP = pd.Timestamp("2026-07-14 13:00:00", tz="UTC")

DATE_COLUMNS = ["created_at", "updated_at", "pushed_at"]

API_DERIVED_FEATURES = [
    "contributors",
    "releases",
    "branches",
    "readme_size",
]

# Columns written by collect_data.py that describe the collection run.  They
# must never become model features.
COLLECTION_METADATA_COLUMNS = [
    "snapshot_timestamp",
    "collection_status",
    "collection_error",
    "contributors_status",
    "releases_status",
    "branches_status",
    "readme_status",
    "contributors_complete",
    "releases_complete",
    "branches_complete",
    "readme_complete",
    "contributors_pages",
    "releases_pages",
    "branches_pages",
]

# Identifier / source columns that are consumed during feature engineering
# (category is a sampling stratum, language/license are one-hot encoded) but
# must not remain in the numeric ML matrix.
IDENTIFIER_COLUMNS = [
    "owner",
    "repository",
    "category",
    "language",
    "license",
    "default_branch",
    *DATE_COLUMNS,
]

NON_FEATURE_COLUMNS = IDENTIFIER_COLUMNS + COLLECTION_METADATA_COLUMNS


def resolve_reference_timestamp(
    df: pd.DataFrame,
    reference_timestamp: object | None = None,
) -> pd.Timestamp:
    """Return the fixed UTC timestamp used for age/recency features.

    Priority: explicit argument, then the latest ``snapshot_timestamp`` in the
    dataframe, then :data:`DEFAULT_REFERENCE_TIMESTAMP`.
    """
    if reference_timestamp is not None:
        timestamp = pd.Timestamp(reference_timestamp)
    elif "snapshot_timestamp" in df.columns:
        snapshots = pd.to_datetime(
            df["snapshot_timestamp"],
            utc=True,
            errors="coerce",
        ).dropna()
        timestamp = (
            snapshots.max()
            if not snapshots.empty
            else DEFAULT_REFERENCE_TIMESTAMP
        )
    else:
        timestamp = DEFAULT_REFERENCE_TIMESTAMP

    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")

    return timestamp.tz_convert("UTC")


def drop_non_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop identifiers and collection metadata from a feature frame."""
    present = [column for column in NON_FEATURE_COLUMNS if column in df.columns]
    return df.drop(columns=present)


def engineer_features(
    df: pd.DataFrame,
    reference_timestamp: object | None = None,
) -> pd.DataFrame:
    """
    Apply the same feature engineering used during training.

    Missing API-derived values (``contributors``, ``releases``, ``branches``,
    ``readme_size``) are deliberately *not* imputed here.  Any ratio that
    depends on a missing source value stays ``NaN`` so a failed API request
    cannot masquerade as a genuine zero.  Callers that need a complete numeric
    matrix should exclude incomplete rows during preprocessing.
    """

    df = df.copy()

    # -----------------------------
    # Convert dates
    # -----------------------------
    for column in DATE_COLUMNS:
        df[column] = pd.to_datetime(df[column], utc=True, errors="coerce")

    reference = resolve_reference_timestamp(df, reference_timestamp)

    # Timestamps can be slightly later than the reference (the collector's
    # snapshot is taken between requests), which would produce a -1 day delta
    # and an infinite recency score.  Clamp at zero: "0 days ago" is the most
    # recent a repository can be.  Missing timestamps stay NaN.
    df["repository_age_days"] = (
        reference - df["created_at"]
    ).dt.days.clip(lower=0)

    df["days_since_last_update"] = (
        reference - df["updated_at"]
    ).dt.days.clip(lower=0)

    df["days_since_last_commit"] = (
        reference - df["pushed_at"]
    ).dt.days.clip(lower=0)

    # -----------------------------
    # Ratio Features
    # -----------------------------
    # All denominators include +1, matching the deployed model.  NaN inputs
    # propagate to NaN outputs; they are never coerced to zero.
    df["fork_star_ratio"] = df["forks"] / (df["stars"] + 1)

    df["stars_per_contributor"] = (
        df["stars"] / (df["contributors"] + 1)
    )

    df["issues_per_star"] = (
        df["open_issues"] / (df["stars"] + 1)
    )

    df["documentation_score"] = (
        df["readme_size"] / 1024
    )

    # -----------------------------
    # Growth Metrics
    # -----------------------------
    df["stars_per_day"] = (
        df["stars"] /
        (df["repository_age_days"] + 1)
    )

    df["contributors_per_day"] = (
        df["contributors"] /
        (df["repository_age_days"] + 1)
    )

    df["releases_per_year"] = (
        df["releases"] * 365 /
        (df["repository_age_days"] + 1)
    )

    # -----------------------------
    # Activity Metrics
    # -----------------------------
    df["commit_recency_score"] = (
        1 / (df["days_since_last_commit"] + 1)
    )

    df["update_recency_score"] = (
        1 / (df["days_since_last_update"] + 1)
    )

    # -----------------------------
    # Community Metrics
    # -----------------------------
    df["contributors_per_branch"] = (
        df["contributors"] /
        (df["branches"] + 1)
    )

    df["watchers_per_star"] = (
        df["watchers"] /
        (df["stars"] + 1)
    )

    df["subscribers_per_star"] = (
        df["subscribers"] /
        (df["stars"] + 1)
    )

    return df
