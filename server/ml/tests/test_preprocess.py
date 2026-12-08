"""Tests for status-aware preprocessing and feature engineering.

All datasets are synthetic; no GitHub requests are made and no production
artifacts or checked-in datasets are touched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ml.scripts.preprocess as preprocess_module
from ml.scripts.preprocess import build_parser, preprocess
from ml.utils.feature_transformer import (
    COLLECTION_METADATA_COLUMNS,
    DEFAULT_REFERENCE_TIMESTAMP,
    drop_non_feature_columns,
    engineer_features,
)

SNAPSHOT = "2024-01-01T00:00:00+00:00"


def base_row(name: str = "repo", **overrides) -> dict:
    row = {
        "owner": "acme",
        "repository": name,
        "category": "Hobby",
        "stars": 100,
        "forks": 10,
        "watchers": 100,
        "subscribers": 5,
        "open_issues": 3,
        "size": 500,
        "language": "Python",
        "topics_count": 2,
        "license": "MIT",
        "default_branch": "main",
        "contributors": 5,
        "releases": 2,
        "branches": 3,
        "readme_size": 2048,
        "has_wiki": True,
        "has_projects": False,
        "has_issues": True,
        "has_pages": False,
        "archived": False,
        "disabled": False,
        "created_at": "2020-01-01T00:00:00Z",
        "updated_at": "2023-12-31T00:00:00Z",
        "pushed_at": "2023-06-01T00:00:00Z",
        "snapshot_timestamp": SNAPSHOT,
        "collection_status": "complete",
        "collection_error": None,
        "contributors_status": "ok",
        "releases_status": "ok",
        "branches_status": "ok",
        "readme_status": "ok",
        "contributors_complete": True,
        "releases_complete": True,
        "branches_complete": True,
        "readme_complete": True,
        "contributors_pages": 1,
        "releases_pages": 1,
        "branches_pages": 1,
    }
    row.update(overrides)
    return row


def write_dataset(tmp_path, rows, name="raw.csv"):
    path = tmp_path / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_genuine_zero_is_preserved_but_failed_request_stays_missing(tmp_path):
    input_path = write_dataset(
        tmp_path,
        [
            base_row(
                "genuine-zero",
                contributors=0,
                contributors_status="empty",
                contributors_complete=True,
            ),
            base_row(
                "failed",
                contributors=0,  # defensive: even an accidental value is ignored
                contributors_status="failed",
                contributors_complete=False,
                collection_status="partial",
                collection_error="contributors: HTTP 500",
            ),
        ],
    )
    output_path = tmp_path / "processed.csv"

    result = preprocess(
        input_file=input_path,
        output_file=output_path,
        incomplete_policy="keep",
    )

    genuine = result[result["repository"] == "genuine-zero"].iloc[0]
    failed = result[result["repository"] == "failed"].iloc[0]

    assert genuine["contributors"] == 0
    assert pd.isna(failed["contributors"])

    # The same guarantee survives the CSV round-trip.
    saved = pd.read_csv(output_path)
    assert saved.loc[saved["repository"] == "genuine-zero", "contributors"].iloc[0] == 0
    assert pd.isna(
        saved.loc[saved["repository"] == "failed", "contributors"].iloc[0]
    )


def test_missing_contributors_releases_branches_and_readme_are_not_zero(tmp_path):
    input_path = write_dataset(
        tmp_path,
        [
            base_row(
                "partial",
                contributors=0,
                releases=0,
                branches=0,
                readme_size=0,
                contributors_status="rate_limited",
                releases_status="unauthorized",
                branches_status="incomplete",
                readme_status="failed",
                contributors_complete=False,
                releases_complete=False,
                branches_complete=False,
                readme_complete=False,
                collection_status="partial",
            )
        ],
    )

    result = preprocess(
        input_file=input_path,
        output_file=tmp_path / "processed.csv",
        incomplete_policy="keep",
    )

    row = result.iloc[0]
    for column in ("contributors", "releases", "branches", "readme_size"):
        assert pd.isna(row[column]), f"{column} was converted to a fake value"


def test_incomplete_rows_are_excluded_by_default(tmp_path):
    input_path = write_dataset(
        tmp_path,
        [
            base_row("complete"),
            base_row(
                "partial",
                releases=0,
                releases_status="rate_limited",
                releases_complete=False,
                collection_status="partial",
            ),
        ],
    )

    result = preprocess(
        input_file=input_path,
        output_file=tmp_path / "processed.csv",
    )

    assert list(result["repository"]) == ["complete"]
    report = result.attrs["preprocess_report"]
    assert report["dataset_type"] == "fresh"
    assert report["excluded_incomplete_rows"] == 1
    assert report["incomplete_policy"] == "exclude"


def test_incomplete_rows_can_be_selectively_retained(tmp_path):
    input_path = write_dataset(
        tmp_path,
        [
            base_row(
                "partial",
                branches=0,
                branches_status="incomplete",
                branches_complete=False,
                collection_status="partial",
            )
        ],
    )

    result = preprocess(
        input_file=input_path,
        output_file=tmp_path / "processed.csv",
        incomplete_policy="keep",
    )

    assert len(result) == 1
    assert pd.isna(result.iloc[0]["branches"])
    assert result.attrs["preprocess_report"]["incomplete_policy"] == "keep"


def test_derived_ratios_stay_missing_when_sources_are_missing(tmp_path):
    input_path = write_dataset(
        tmp_path,
        [
            base_row(
                "zero",
                contributors=0,
                releases=0,
                branches=0,
                readme_size=0,
            ),
            base_row(
                "missing",
                contributors=0,
                releases=0,
                branches=0,
                readme_size=0,
                contributors_status="forbidden",
                releases_status="rate_limited",
                branches_status="incomplete",
                readme_status="failed",
                contributors_complete=False,
                releases_complete=False,
                branches_complete=False,
                readme_complete=False,
                collection_status="partial",
            ),
        ],
    )
    processed = preprocess(
        input_file=input_path,
        output_file=tmp_path / "processed.csv",
        incomplete_policy="keep",
    )
    engineered = engineer_features(processed)

    zero = engineered[engineered["repository"] == "zero"].iloc[0]
    missing = engineered[engineered["repository"] == "missing"].iloc[0]

    # Genuine zeros produce valid (not necessarily zero) ratios.
    assert zero["stars_per_contributor"] == 100
    assert zero["documentation_score"] == 0
    assert zero["releases_per_year"] == 0
    assert zero["contributors_per_branch"] == 0

    # Missing source values must not be turned into zero/derived values.
    for column in (
        "stars_per_contributor",
        "contributors_per_day",
        "releases_per_year",
        "documentation_score",
        "contributors_per_branch",
    ):
        assert pd.isna(missing[column]), f"{column} used a missing source value"


def test_snapshot_timestamp_is_used_as_fixed_reference():
    df = pd.DataFrame([base_row("snapshot")])
    engineered = engineer_features(df)

    expected_age = (pd.Timestamp(SNAPSHOT) - pd.Timestamp("2020-01-01T00:00:00Z")).days
    assert engineered.iloc[0]["repository_age_days"] == expected_age
    assert "snapshot_timestamp" in engineered.columns
    assert engineered.iloc[0]["snapshot_timestamp"] == SNAPSHOT

    explicit = pd.Timestamp("2025-01-01T00:00:00Z")
    engineered_explicit = engineer_features(df, reference_timestamp=explicit)
    assert engineered_explicit.iloc[0]["repository_age_days"] == (
        explicit - pd.Timestamp("2020-01-01T00:00:00Z")
    ).days

    legacy = pd.DataFrame([base_row("legacy")]).drop(columns=["snapshot_timestamp"])
    engineered_legacy = engineer_features(legacy)
    assert engineered_legacy.iloc[0]["repository_age_days"] == (
        DEFAULT_REFERENCE_TIMESTAMP - pd.Timestamp("2020-01-01T00:00:00Z")
    ).days


def test_future_timestamps_are_clamped_and_stay_finite():
    # The collector's snapshot is taken between requests, so a repository can
    # be pushed/updated a few seconds after it.  The resulting -1 day delta
    # must clamp to zero instead of producing an infinite recency score.
    df = pd.DataFrame(
        [
            base_row(
                "future",
                created_at="2024-01-02T00:00:00Z",
                updated_at="2024-01-05T00:00:00Z",
                pushed_at="2024-01-03T00:00:00Z",
            )
        ]
    )
    engineered = engineer_features(df)
    row = engineered.iloc[0]

    assert row["repository_age_days"] == 0
    assert row["days_since_last_update"] == 0
    assert row["days_since_last_commit"] == 0

    # 0 days means "most recent", so both recency scores are 1 (finite).
    assert row["commit_recency_score"] == 1
    assert row["update_recency_score"] == 1
    assert np.isfinite(row["commit_recency_score"])
    assert np.isfinite(row["update_recency_score"])

    model_frame = drop_non_feature_columns(engineered)
    numeric = model_frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    assert np.isfinite(numeric).all()


def test_past_timestamps_are_unchanged_by_clamping():
    engineered = engineer_features(pd.DataFrame([base_row("past")]))
    row = engineered.iloc[0]

    assert row["repository_age_days"] == (
        pd.Timestamp(SNAPSHOT) - pd.Timestamp("2020-01-01T00:00:00Z")
    ).days
    assert row["days_since_last_update"] == (
        pd.Timestamp(SNAPSHOT) - pd.Timestamp("2023-12-31T00:00:00Z")
    ).days
    assert row["days_since_last_commit"] == (
        pd.Timestamp(SNAPSHOT) - pd.Timestamp("2023-06-01T00:00:00Z")
    ).days

    assert row["commit_recency_score"] == 1 / (
        row["days_since_last_commit"] + 1
    )
    assert row["update_recency_score"] == 1 / (
        row["days_since_last_update"] + 1
    )
    assert np.isfinite(row["commit_recency_score"])
    assert np.isfinite(row["update_recency_score"])


def test_missing_timestamps_stay_missing_after_clamping():
    engineered = engineer_features(
        pd.DataFrame(
            [
                base_row(
                    "no-dates",
                    created_at=None,
                    updated_at=None,
                    pushed_at=None,
                )
            ]
        )
    )
    row = engineered.iloc[0]

    # Clamping must not turn a missing timestamp into zero.
    for column in (
        "repository_age_days",
        "days_since_last_update",
        "days_since_last_commit",
    ):
        assert pd.isna(row[column]), f"{column} imputed a missing timestamp"

    # ...and recency/growth scores built on them stay missing, not infinite.
    for column in (
        "commit_recency_score",
        "update_recency_score",
        "stars_per_day",
        "contributors_per_day",
        "releases_per_year",
    ):
        assert pd.isna(row[column]), f"{column} used a missing timestamp"
        assert not np.isinf(row[column]), f"{column} became infinite"


def test_collection_metadata_never_enters_the_model_matrix():
    engineered = engineer_features(pd.DataFrame([base_row("metadata")]))

    # Metadata is preserved for auditability...
    assert "snapshot_timestamp" in engineered.columns
    assert "collection_status" in engineered.columns

    # ...but it is removed before scaling/PCA.
    model_frame = drop_non_feature_columns(engineered)
    for column in COLLECTION_METADATA_COLUMNS:
        assert column not in model_frame.columns
    for column in (
        "owner",
        "repository",
        "category",
        "language",
        "license",
        "default_branch",
        "created_at",
        "updated_at",
        "pushed_at",
    ):
        assert column not in model_frame.columns
    assert "stars_per_contributor" in model_frame.columns
    assert "readme_size" in model_frame.columns


def test_explicit_input_and_output_paths(tmp_path):
    input_path = write_dataset(tmp_path, [base_row("explicit")], name="custom_raw.csv")
    output_path = tmp_path / "nested" / "custom_processed.csv"

    result = preprocess(input_file=input_path, output_file=output_path)

    assert output_path.exists()
    assert len(result) == 1
    assert result.attrs["preprocess_report"]["input_file"] == str(input_path)
    assert result.attrs["preprocess_report"]["output_file"] == str(output_path)


def test_cli_accepts_explicit_paths_and_policy(tmp_path):
    args = build_parser().parse_args(
        [
            "--input",
            str(tmp_path / "in.csv"),
            "--output",
            str(tmp_path / "out.csv"),
            "--incomplete-policy",
            "keep",
            "--overwrite",
        ]
    )

    assert args.input == str(tmp_path / "in.csv")
    assert args.output == str(tmp_path / "out.csv")
    assert args.incomplete_policy == "keep"
    assert args.overwrite is True


def test_existing_output_is_not_overwritten_without_permission(tmp_path):
    input_path = write_dataset(tmp_path, [base_row("safe")])
    output_path = tmp_path / "processed.csv"
    output_path.write_text("do not touch", encoding="utf-8")

    with pytest.raises(SystemExit):
        preprocess(input_file=input_path, output_file=output_path)

    assert output_path.read_text(encoding="utf-8") == "do not touch"


def test_explicit_overwrite_allows_replacing_output(tmp_path):
    input_path = write_dataset(tmp_path, [base_row("replace")])
    output_path = tmp_path / "processed.csv"
    output_path.write_text("old content", encoding="utf-8")

    preprocess(input_file=input_path, output_file=output_path, overwrite=True)

    saved = pd.read_csv(output_path)
    assert len(saved) == 1
    assert saved.iloc[0]["repository"] == "replace"


def test_checked_in_raw_dataset_is_never_a_preprocessing_output(tmp_path, monkeypatch):
    legacy = tmp_path / "repository_dataset.csv"
    legacy.write_text("legacy", encoding="utf-8")
    monkeypatch.setattr(preprocess_module, "LEGACY_RAW_FILE", legacy)

    input_path = write_dataset(tmp_path, [base_row("safe")])

    with pytest.raises(SystemExit):
        preprocess(
            input_file=input_path,
            output_file=legacy,
            overwrite=True,
        )

    assert legacy.read_text(encoding="utf-8") == "legacy"


def test_legacy_dataset_keeps_historical_workflow(tmp_path):
    legacy = pd.DataFrame([base_row("legacy")]).drop(
        columns=COLLECTION_METADATA_COLUMNS
    )
    legacy.loc[0, "contributors"] = None
    legacy.loc[0, "releases"] = None
    legacy.loc[0, "readme_size"] = None
    input_path = tmp_path / "legacy.csv"
    legacy.to_csv(input_path, index=False)

    result = preprocess(
        input_file=input_path,
        output_file=tmp_path / "processed.csv",
    )

    row = result.iloc[0]
    assert row["contributors"] == 0
    assert row["releases"] == 0
    assert row["readme_size"] == 0
    assert result.attrs["preprocess_report"]["dataset_type"] == "legacy"
    assert result.attrs["preprocess_report"]["incomplete_policy"] == "legacy_fillna_zero"
