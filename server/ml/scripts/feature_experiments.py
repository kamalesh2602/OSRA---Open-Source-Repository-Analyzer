"""Read-only feature-engineering and data-quality experiments for OSRA.

This script does not modify the production pipeline or the checked-in model
artifacts. It rebuilds the engineered feature matrix from
``data/processed/processed_dataset.csv`` using a *fixed* reference date, then
compares several feature variants with the same preprocessing methodology:

* StandardScaler
* PCA(n_components=0.95, random_state=42)
* KMeans(K=2..10, random_state=42, n_init=20)

For each variant it reports Silhouette, Davies-Bouldin, Calinski-Harabasz,
cluster-size distributions, category diagnostics (descriptive only), K=5 seed
stability, and an equal-dimensionality sensitivity check.

The checked-in ``feature_dataset.csv`` is evaluated separately as the deployed
baseline anchor and is never overwritten.

Run from the ``server`` directory:

    python -m ml.scripts.feature_experiments
    python -m ml.scripts.feature_experiments --input-dataset ml/data/processed/processed_dataset_fresh.csv

An explicit input path defaults to an isolated timestamped fresh-data result
directory; the legacy no-argument workflow retains its existing output location.

Results are written to ``server/ml/feature_experiments/``.
"""

from __future__ import annotations

import json
import argparse
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.utils.feature_transformer import (
    engineer_features,
    resolve_reference_timestamp,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATASET = BASE_DIR / "data" / "processed" / "processed_dataset.csv"
CHECKED_IN_FEATURE_DATASET = BASE_DIR / "data" / "processed" / "feature_dataset.csv"
CHECKED_IN_CLUSTERED_DATASET = BASE_DIR / "data" / "processed" / "clustered_dataset.csv"
RESULTS_DIR = BASE_DIR / "feature_experiments"

# The checked-in artifacts were produced against a repository snapshot whose
# latest updated_at value is 2026-07-14 12:26:20 UTC. Age/recency features were
# floored to whole days, so the exact original timestamp cannot be recovered.
# This fixed anchor reproduces the checked-in 27-PC matrix very closely and is
# used for every variant so the experiment is reproducible.
REFERENCE_DATE = pd.Timestamp("2026-07-14 13:00:00", tz="UTC")
REFERENCE_DATE_TEXT = "2026-07-14T13:00:00+00:00"

RANDOM_STATE = 42
N_INIT = 20
K_RANGE = range(2, 11)
PCA_VARIANCE = 0.95
STABILITY_K = 5
STABILITY_SEEDS = [RANDOM_STATE] + list(range(0, 29))
SEPARATOR_WIDTH = 96

TOP_LANGUAGES = [
    "Python",
    "JavaScript",
    "TypeScript",
    "Java",
    "C",
    "C++",
    "Go",
    "Rust",
]
# OneHotEncoder sorts categories lexicographically; pass the sorted order so the
# reconstructed columns match the checked-in encoder.
LANGUAGE_CATEGORIES = sorted(TOP_LANGUAGES + ["Other"])


# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
RAW_NUMERIC = [
    "stars",
    "forks",
    "watchers",
    "subscribers",
    "open_issues",
    "size",
    "topics_count",
    "contributors",
    "releases",
    "branches",
    "readme_size",
    "has_wiki",
    "has_projects",
    "has_issues",
    "has_pages",
    "archived",
    "disabled",
]

ENGINEERED = [
    "repository_age_days",
    "days_since_last_update",
    "days_since_last_commit",
    "fork_star_ratio",
    "stars_per_contributor",
    "issues_per_star",
    "documentation_score",
    "stars_per_day",
    "contributors_per_day",
    "releases_per_year",
    "commit_recency_score",
    "update_recency_score",
    "contributors_per_branch",
    "watchers_per_star",
    "subscribers_per_star",
]

BASELINE_FEATURES = RAW_NUMERIC + ENGINEERED

TIME_DERIVED = [
    "repository_age_days",
    "days_since_last_update",
    "days_since_last_commit",
    "stars_per_day",
    "contributors_per_day",
    "releases_per_year",
    "commit_recency_score",
    "update_recency_score",
]

CAPPED_COLUMNS = ["contributors", "releases", "branches"]
CAPPED_DERIVED = [
    "stars_per_contributor",
    "contributors_per_day",
    "releases_per_year",
    "contributors_per_branch",
]
CAPPED_RELATED = CAPPED_COLUMNS + CAPPED_DERIVED

REDUNDANT_COLUMNS = [
    "watchers",  # exact duplicate of stars
    "documentation_score",  # exact linear duplicate of readme_size / 1024
    "watchers_per_star",  # near-constant deterministic function of stars
    "disabled",  # constant zero
    "update_recency_score",  # monotone duplicate of days_since_last_update
    "commit_recency_score",  # monotone duplicate of days_since_last_commit
]

RARE_LANGUAGE_COLUMNS = ["language_C", "language_C++", "language_Rust"]
LOW_INFORMATION_COLUMNS = ["has_issues"]


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    description: str
    drop_columns: frozenset[str]
    log_transform: bool


VARIANTS = [
    Variant(
        key="V0_baseline",
        label="Baseline",
        description="Current production feature set (41 features).",
        drop_columns=frozenset(),
        log_transform=False,
    ),
    Variant(
        key="V1_remove_redundant",
        label="Remove redundant",
        description="Drop exact/near-duplicate and constant features.",
        drop_columns=frozenset(REDUNDANT_COLUMNS),
        log_transform=False,
    ),
    Variant(
        key="V2_log1p",
        label="Log1p",
        description="Log1p-transform highly skewed non-negative features.",
        drop_columns=frozenset(),
        log_transform=True,
    ),
    Variant(
        key="V3_drop_capped",
        label="Drop API-capped",
        description=(
            "Drop capped contributors/releases/branches and derived ratios."
        ),
        drop_columns=frozenset(CAPPED_RELATED),
        log_transform=False,
    ),
    Variant(
        key="V4_all_fixes",
        label="All fixes",
        description="Remove redundant + drop capped + log1p.",
        drop_columns=frozenset(set(REDUNDANT_COLUMNS) | set(CAPPED_RELATED)),
        log_transform=True,
    ),
    Variant(
        key="V5_drop_capped_log",
        label="Drop capped + log1p",
        description="Drop capped features and log1p-transform the rest.",
        drop_columns=frozenset(CAPPED_RELATED),
        log_transform=True,
    ),
    Variant(
        key="V6_selected",
        label="Selected combination",
        description=(
            "Drop capped + log1p + drop rare language one-hots and the "
            "near-constant has_issues flag."
        ),
        drop_columns=frozenset(
            set(CAPPED_RELATED)
            | set(RARE_LANGUAGE_COLUMNS)
            | set(LOW_INFORMATION_COLUMNS)
        ),
        log_transform=True,
    ),
    Variant(
        key="V7_minimal_all_fixes",
        label="Minimal all-fixes",
        description=(
            "Remove redundant + drop capped + log1p + drop rare language "
            "one-hots and has_issues."
        ),
        drop_columns=frozenset(
            set(REDUNDANT_COLUMNS)
            | set(CAPPED_RELATED)
            | set(RARE_LANGUAGE_COLUMNS)
            | set(LOW_INFORMATION_COLUMNS)
        ),
        log_transform=True,
    ),
]


class ExperimentError(RuntimeError):
    """A user-facing error printed without a traceback."""


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def print_header(title: str) -> None:
    print("\n" + "=" * SEPARATOR_WIDTH)
    print(title)
    print("=" * SEPARATOR_WIDTH)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR.parent)).replace("\\", "/")
    except ValueError:
        return str(path)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "n/a"
        return f"{float(value):.{digits}f}"
    return str(value)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def print_table(
    headers: list[str],
    rows: list[list[Any]],
    aligns: list[str] | None = None,
) -> None:
    if not rows:
        print("  (no rows)")
        return

    rendered = [[str(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in rendered:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    aligns = aligns or ["left"] * len(headers)

    def rule() -> str:
        return "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def render_row(values: list[str]) -> str:
        cells = []
        for value, width, align in zip(values, widths, aligns):
            padded = value.rjust(width) if align == "right" else value.ljust(width)
            cells.append(f" {padded} ")
        return "|" + "|".join(cells) + "|"

    print(rule())
    print(render_row(headers))
    print(rule())
    for row in rendered:
        print(render_row(row))
    print(rule())


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=0))


def _sizes_text(sizes: list[int] | None) -> str:
    if not sizes:
        return "n/a"
    return "/".join(str(value) for value in sizes)


# ---------------------------------------------------------------------------
# Data loading and engineering
# ---------------------------------------------------------------------------
def load_processed_dataset(dataset_path: Path = PROCESSED_DATASET) -> pd.DataFrame:
    dataset_path = dataset_path.resolve()
    if not dataset_path.exists():
        raise ExperimentError(
            f"Missing processed dataset: {_rel(dataset_path)}\n"
            "Run the existing preprocessing stage first, or restore the "
            "checked-in dataset."
        )
    try:
        frame = pd.read_csv(dataset_path)
    except Exception as exc:  # pragma: no cover - defensive
        raise ExperimentError(
            f"Could not read {_rel(dataset_path)}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    required = set(
        [
            "owner",
            "repository",
            "category",
            "language",
            "created_at",
            "updated_at",
            "pushed_at",
        ]
        + RAW_NUMERIC
    )
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ExperimentError(
            "Processed dataset is missing required columns: "
            + ", ".join(missing)
        )
    if frame.empty:
        raise ExperimentError(f"Dataset is empty: {_rel(dataset_path)}")
    if frame[["owner", "repository"]].duplicated().any():
        duplicates = int(frame[["owner", "repository"]].duplicated().sum())
        raise ExperimentError(
            f"Dataset contains {duplicates} duplicate owner/repository rows."
        )
    if frame[RAW_NUMERIC].isna().any().any():
        raise ExperimentError(
            "Dataset contains missing values in numeric feature columns."
        )
    return frame


def engineer_features_with_reference(
    df: pd.DataFrame, reference_date: pd.Timestamp
) -> pd.DataFrame:
    """Mirror of ml/utils/feature_transformer.py with an explicit reference date.

    The production helper uses pd.Timestamp.now(); that makes the feature matrix
    depend on when the pipeline runs. This experiment deliberately fixes the
    reference date so every variant is reproducible.
    """
    frame = df.copy()
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
    frame["updated_at"] = pd.to_datetime(frame["updated_at"], utc=True)
    frame["pushed_at"] = pd.to_datetime(frame["pushed_at"], utc=True)

    frame["repository_age_days"] = (reference_date - frame["created_at"]).dt.days
    frame["days_since_last_update"] = (
        reference_date - frame["updated_at"]
    ).dt.days
    frame["days_since_last_commit"] = (
        reference_date - frame["pushed_at"]
    ).dt.days

    frame["fork_star_ratio"] = frame["forks"] / (frame["stars"] + 1)
    frame["stars_per_contributor"] = frame["stars"] / (
        frame["contributors"] + 1
    )
    frame["issues_per_star"] = frame["open_issues"] / (frame["stars"] + 1)
    frame["documentation_score"] = frame["readme_size"] / 1024

    frame["stars_per_day"] = frame["stars"] / (
        frame["repository_age_days"] + 1
    )
    frame["contributors_per_day"] = frame["contributors"] / (
        frame["repository_age_days"] + 1
    )
    frame["releases_per_year"] = (
        frame["releases"] * 365 / (frame["repository_age_days"] + 1)
    )

    frame["commit_recency_score"] = 1 / (
        frame["days_since_last_commit"] + 1
    )
    frame["update_recency_score"] = 1 / (
        frame["days_since_last_update"] + 1
    )

    frame["contributors_per_branch"] = frame["contributors"] / (
        frame["branches"] + 1
    )
    frame["watchers_per_star"] = frame["watchers"] / (frame["stars"] + 1)
    frame["subscribers_per_star"] = frame["subscribers"] / (frame["stars"] + 1)

    return frame


def build_language_matrix(engineered: pd.DataFrame) -> pd.DataFrame:
    grouped = engineered["language"].apply(
        lambda value: value if value in TOP_LANGUAGES else "Other"
    )
    encoder = OneHotEncoder(
        categories=[LANGUAGE_CATEGORIES],
        sparse_output=False,
        handle_unknown="ignore",
        dtype=float,
    )
    encoded = encoder.fit_transform(grouped.to_frame("language"))
    return pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(["language"]),
        index=engineered.index,
    )


# ---------------------------------------------------------------------------
# Feature audit
# ---------------------------------------------------------------------------
def build_feature_audit(
    engineered: pd.DataFrame, language_matrix: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def describe(series: pd.Series, feature: str, feature_type: str) -> dict[str, Any]:
        numeric = pd.to_numeric(series, errors="coerce")
        binary = numeric.nunique(dropna=False) <= 2
        q1 = float(numeric.quantile(0.25))
        q3 = float(numeric.quantile(0.75))
        iqr = q3 - q1
        if binary:
            outliers = None
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = int(((numeric < lower) | (numeric > upper)).sum())

        notes = []
        if numeric.nunique(dropna=False) <= 1:
            notes.append("constant / zero variance")
        if feature in CAPPED_COLUMNS:
            notes.append("GitHub API 30-item cap")
        if feature in CAPPED_DERIVED:
            notes.append("derived from capped feature(s)")
        if feature in TIME_DERIVED:
            notes.append("time-derived (fixed reference date)")
        if feature == "watchers":
            notes.append("exact duplicate of stars")
        if feature == "documentation_score":
            notes.append("exact linear duplicate of readme_size / 1024")
        if feature == "watchers_per_star":
            notes.append("near-constant; deterministic function of stars")
        if feature == "update_recency_score":
            notes.append("monotone duplicate of days_since_last_update")
        if feature == "commit_recency_score":
            notes.append("monotone duplicate of days_since_last_commit")
        if feature == "disabled":
            notes.append("all values are zero")
        if feature == "has_issues":
            notes.append("near-constant binary (93.6% ones)")
        if feature_type == "language_one_hot" and int((numeric > 0).sum()) < 10:
            notes.append("rare language category (<10 repositories)")
        if binary and feature_type != "language_one_hot":
            notes.append("binary indicator")

        return {
            "feature": feature,
            "feature_type": feature_type,
            "min": float(numeric.min()),
            "q1": q1,
            "median": float(numeric.median()),
            "q3": q3,
            "max": float(numeric.max()),
            "mean": float(numeric.mean()),
            "std": float(numeric.std()),
            "skew": None if binary else float(numeric.skew()),
            "kurtosis": None if binary else float(numeric.kurt()),
            "unique": int(numeric.nunique(dropna=False)),
            "nonzero": int((numeric != 0).sum()),
            "zeros": int((numeric == 0).sum()),
            "iqr_outliers": outliers,
            "at_cap_30": (
                int((numeric >= 30).sum()) if feature in CAPPED_COLUMNS else None
            ),
            "notes": "; ".join(notes),
        }

    for feature in BASELINE_FEATURES:
        feature_type = "raw_numeric" if feature in RAW_NUMERIC else "engineered"
        rows.append(describe(engineered[feature], feature, feature_type))

    for feature in language_matrix.columns:
        rows.append(describe(language_matrix[feature], feature, "language_one_hot"))

    return pd.DataFrame(rows)


def relationship_note(left: str, right: str) -> str:
    pair = {left, right}
    if pair == {"stars", "watchers"}:
        return "exact duplicate"
    if pair == {"readme_size", "documentation_score"}:
        return "exact linear duplicate (divide by 1024)"
    if pair == {"days_since_last_update", "update_recency_score"}:
        return "monotone duplicate (1 / (x + 1))"
    if pair == {"days_since_last_commit", "commit_recency_score"}:
        return "monotone duplicate (1 / (x + 1))"
    if pair == {"stars", "watchers_per_star"}:
        return "deterministic monotone function of stars"
    if "releases" in pair and "releases_per_year" in pair:
        return "ratio derived from releases"
    if "contributors" in pair and "stars_per_contributor" in pair:
        return "ratio derived from contributors"
    if "stars" in pair and "stars_per_day" in pair:
        return "ratio derived from stars"
    return "strong correlation"


def build_redundancy_report(engineered: pd.DataFrame) -> pd.DataFrame:
    frame = engineered[BASELINE_FEATURES]
    pearson = frame.corr(method="pearson")
    spearman = frame.corr(method="spearman")
    columns = list(frame.columns)
    rows = []
    for index, left in enumerate(columns):
        for right in columns[index + 1 :]:
            p = float(pearson.loc[left, right])
            s = float(spearman.loc[left, right])
            if abs(p) >= 0.95 or abs(s) >= 0.95:
                rows.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "pearson": p,
                        "spearman": s,
                        "abs_max": max(abs(p), abs(s)),
                        "relationship": relationship_note(left, right),
                    }
                )
    report = pd.DataFrame(rows)
    if not report.empty:
        report = report.sort_values(
            "abs_max", ascending=False
        ).reset_index(drop=True)
    return report


def build_data_quality_summary(df: pd.DataFrame) -> dict[str, Any]:
    caps = {}
    for column in CAPPED_COLUMNS:
        at_cap = int((df[column] >= 30).sum())
        caps[column] = {
            "max_observed": int(df[column].max()),
            "count_at_cap_30": at_cap,
            "share_at_cap": float(at_cap / len(df)),
        }

    zero_counts = {
        column: int((df[column] == 0).sum())
        for column in (
            "contributors",
            "releases",
            "branches",
            "open_issues",
            "readme_size",
            "subscribers",
        )
    }

    category_popularity = (
        df.groupby("category")[
            ["stars", "forks", "contributors", "releases", "size"]
        ]
        .median()
        .round(2)
        .to_dict(orient="index")
    )

    language_counts = {
        str(key): int(value)
        for key, value in df["language"].value_counts().items()
    }

    return {
        "repositories": int(len(df)),
        "missing_values": int(df[RAW_NUMERIC].isna().sum().sum()),
        "duplicate_owner_repository": int(
            df.duplicated(subset=["owner", "repository"]).sum()
        ),
        "category_counts": {
            str(key): int(value)
            for key, value in df["category"].value_counts().items()
        },
        "language_counts": language_counts,
        "stars_equal_watchers": int((df["stars"] == df["watchers"]).sum()),
        "archived_repositories": int(df["archived"].sum()),
        "disabled_repositories": int(df["disabled"].sum()),
        "github_page_caps": caps,
        "zero_counts": zero_counts,
        "category_median_popularity": category_popularity,
        "date_ranges": {
            "created_at_min": str(pd.to_datetime(df["created_at"], utc=True).min()),
            "created_at_max": str(pd.to_datetime(df["created_at"], utc=True).max()),
            "updated_at_max": str(pd.to_datetime(df["updated_at"], utc=True).max()),
            "pushed_at_max": str(pd.to_datetime(df["pushed_at"], utc=True).max()),
        },
        "time_derived_features": TIME_DERIVED,
    }


# ---------------------------------------------------------------------------
# Variant construction
# ---------------------------------------------------------------------------
def build_variant_frame(
    engineered: pd.DataFrame,
    language_matrix: pd.DataFrame,
    variant: Variant,
) -> tuple[pd.DataFrame, list[str]]:
    numeric = engineered[BASELINE_FEATURES]
    frame = pd.concat(
        [
            numeric.reset_index(drop=True),
            language_matrix.reset_index(drop=True),
        ],
        axis=1,
    )

    drop = [column for column in variant.drop_columns if column in frame.columns]
    frame = frame.drop(columns=drop)

    log_columns: list[str] = []
    if variant.log_transform:
        for column in numeric.columns:
            if column not in frame.columns:
                continue
            series = numeric[column]
            skew = series.skew()
            if (
                series.nunique(dropna=False) > 2
                and series.min() >= 0
                and not pd.isna(skew)
                and skew > 1.0
            ):
                log_columns.append(column)
        for column in log_columns:
            frame[column] = np.log1p(frame[column])

    return frame, log_columns


def fit_pca(
    frame: pd.DataFrame, n_components: float | int | None = None
) -> tuple[StandardScaler, PCA, np.ndarray]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame)
    if n_components is None:
        pca = PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE)
    else:
        pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    matrix = pca.fit_transform(scaled)
    return scaler, pca, matrix


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_k_sweep(
    matrix: np.ndarray, category_codes: np.ndarray, variant_key: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in K_RANGE:
        if k >= matrix.shape[0]:
            rows.append(
                {
                    "variant": variant_key,
                    "k": int(k),
                    "status": "skipped: k >= number of rows",
                    "silhouette": None,
                    "davies_bouldin": None,
                    "calinski_harabasz": None,
                    "inertia": None,
                    "cluster_sizes": None,
                }
            )
            continue

        try:
            model = KMeans(
                n_clusters=k,
                random_state=RANDOM_STATE,
                n_init=N_INIT,
            )
            labels = model.fit_predict(matrix)
            sizes = np.bincount(labels, minlength=k)
            rows.append(
                {
                    "variant": variant_key,
                    "k": int(k),
                    "status": "ok",
                    "inertia": float(model.inertia_),
                    "silhouette": float(silhouette_score(matrix, labels)),
                    "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
                    "calinski_harabasz": float(
                        calinski_harabasz_score(matrix, labels)
                    ),
                    "cluster_sizes": sizes.tolist(),
                    "cluster_sizes_text": _sizes_text(sizes.tolist()),
                    "min_cluster_size": int(sizes.min()),
                    "max_cluster_size": int(sizes.max()),
                    "n_singletons": int((sizes == 1).sum()),
                    "n_empty": int((sizes == 0).sum()),
                    "largest_cluster_share": float(sizes.max() / len(labels)),
                    "ari_vs_category": float(
                        adjusted_rand_score(category_codes, labels)
                    ),
                    "nmi_vs_category": float(
                        normalized_mutual_info_score(category_codes, labels)
                    ),
                    "n_iter": int(model.n_iter_),
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            rows.append(
                {
                    "variant": variant_key,
                    "k": int(k),
                    "status": f"failed: {type(exc).__name__}: {exc}",
                    "silhouette": None,
                    "davies_bouldin": None,
                    "calinski_harabasz": None,
                    "inertia": None,
                    "cluster_sizes": None,
                }
            )
    return rows


def best_row(
    rows: list[dict[str, Any]], key: str, maximize: bool
) -> dict[str, Any] | None:
    candidates = [row for row in rows if row.get(key) is not None]
    if not candidates:
        return None
    if maximize:
        return max(candidates, key=lambda row: row[key])
    return min(candidates, key=lambda row: row[key])


def evaluate_stability(matrix: np.ndarray) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    reference_labels: np.ndarray | None = None

    for seed in STABILITY_SEEDS:
        try:
            model = KMeans(
                n_clusters=STABILITY_K,
                random_state=seed,
                n_init=N_INIT,
            )
            labels = model.fit_predict(matrix)
            sizes = np.bincount(labels, minlength=STABILITY_K).tolist()
            runs.append(
                {
                    "seed": int(seed),
                    "status": "ok",
                    "inertia": float(model.inertia_),
                    "silhouette": float(silhouette_score(matrix, labels)),
                    "cluster_sizes": sizes,
                    "n_iter": int(model.n_iter_),
                    "labels": labels,
                }
            )
            if int(seed) == RANDOM_STATE:
                reference_labels = labels
        except Exception as exc:  # pragma: no cover - defensive
            runs.append(
                {
                    "seed": int(seed),
                    "status": f"failed: {type(exc).__name__}: {exc}",
                    "inertia": None,
                    "silhouette": None,
                    "cluster_sizes": None,
                    "labels": None,
                }
            )

    successful = [run for run in runs if run["status"] == "ok"]
    if reference_labels is None and successful:
        reference_labels = successful[0]["labels"]

    ari_values: list[float] = []
    for run in runs:
        if run["status"] != "ok" or reference_labels is None:
            run["ari_vs_reference"] = None
            continue
        ari = float(adjusted_rand_score(reference_labels, run["labels"]))
        run["ari_vs_reference"] = ari
        ari_values.append(ari)

    pairwise_aris: list[float] = []
    for index, left in enumerate(successful):
        for right in successful[index + 1 :]:
            pairwise_aris.append(
                float(adjusted_rand_score(left["labels"], right["labels"]))
            )

    unique_partitions = {
        tuple(
            pd.factorize(run["labels"], sort=False)[0].tolist()
        )
        for run in successful
    }
    identical = sum(1 for value in ari_values if value >= 1.0 - 1e-12)

    silhouette_mean, silhouette_std = _mean_std(
        [run["silhouette"] for run in successful if run["silhouette"] is not None]
    )
    inertia_mean, inertia_std = _mean_std(
        [run["inertia"] for run in successful if run["inertia"] is not None]
    )
    ari_mean, ari_std = _mean_std(ari_values)
    pairwise_mean, pairwise_std = _mean_std(pairwise_aris)

    # Labels are not JSON-serializable and are no longer needed.
    for run in runs:
        run.pop("labels", None)

    return {
        "k": STABILITY_K,
        "seeds": [int(seed) for seed in STABILITY_SEEDS],
        "reference_seed": RANDOM_STATE,
        "runs": runs,
        "summary": {
            "n_runs": len(runs),
            "n_successful": len(successful),
            "silhouette_mean": silhouette_mean,
            "silhouette_std": silhouette_std,
            "silhouette_min": (
                float(min(run["silhouette"] for run in successful))
                if successful
                else None
            ),
            "silhouette_max": (
                float(max(run["silhouette"] for run in successful))
                if successful
                else None
            ),
            "inertia_mean": inertia_mean,
            "inertia_std": inertia_std,
            "ari_vs_reference_mean": ari_mean,
            "ari_vs_reference_std": ari_std,
            "ari_vs_reference_min": float(min(ari_values)) if ari_values else None,
            "ari_vs_reference_max": float(max(ari_values)) if ari_values else None,
            "pairwise_ari_mean": pairwise_mean,
            "pairwise_ari_std": pairwise_std,
            "pairwise_ari_min": (
                float(min(pairwise_aris)) if pairwise_aris else None
            ),
            "pairwise_ari_max": (
                float(max(pairwise_aris)) if pairwise_aris else None
            ),
            "identical_partition_runs": int(identical),
            "unique_partitions": int(len(unique_partitions)),
            "note": (
                "Standard deviations are population standard deviations "
                "(ddof=0). ARI compares each run to the seed-42 reference; "
                "pairwise ARI compares all pairs of successful runs."
            ),
        },
    }


def evaluate_category_separation(
    matrix: np.ndarray, category_codes: np.ndarray
) -> dict[str, float]:
    return {
        "category_silhouette": float(
            silhouette_score(matrix, category_codes)
        ),
        "category_davies_bouldin": float(
            davies_bouldin_score(matrix, category_codes)
        ),
        "category_calinski_harabasz": float(
            calinski_harabasz_score(matrix, category_codes)
        ),
    }


def evaluate_equal_dimension(
    frame: pd.DataFrame,
    n_components: int,
    category_codes: np.ndarray,
) -> dict[str, Any]:
    _, pca, matrix = fit_pca(frame, n_components=n_components)
    model = KMeans(
        n_clusters=STABILITY_K,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )
    labels = model.fit_predict(matrix)
    sizes = np.bincount(labels, minlength=STABILITY_K).tolist()
    return {
        "n_components": int(pca.n_components_),
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "silhouette": float(silhouette_score(matrix, labels)),
        "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
        "cluster_sizes": sizes,
        "min_cluster_size": int(min(sizes)),
        "ari_vs_category": float(adjusted_rand_score(category_codes, labels)),
        "nmi_vs_category": float(
            normalized_mutual_info_score(category_codes, labels)
        ),
    }


# ---------------------------------------------------------------------------
# Variant execution
# ---------------------------------------------------------------------------
def run_variant(
    variant: Variant,
    engineered: pd.DataFrame,
    language_matrix: pd.DataFrame,
    category_codes: np.ndarray,
    category_values: pd.Series,
) -> dict[str, Any]:
    frame, log_columns = build_variant_frame(
        engineered, language_matrix, variant
    )
    scaler, pca, matrix = fit_pca(frame)
    rows = evaluate_k_sweep(matrix, category_codes, variant.key)
    stability = evaluate_stability(matrix)
    category_separation = evaluate_category_separation(matrix, category_codes)

    best_silhouette = best_row(rows, "silhouette", maximize=True)
    best_davies = best_row(rows, "davies_bouldin", maximize=False)
    best_calinski = best_row(rows, "calinski_harabasz", maximize=True)
    k5_row = next((row for row in rows if int(row.get("k", -1)) == 5), None)
    if k5_row is None:
        raise ExperimentError(f"Variant {variant.key} did not produce K=5.")

    # K=5 and K=2 labels are only recomputed for descriptive crosstabs.
    def labels_at(k: int) -> np.ndarray:
        model = KMeans(
            n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT
        )
        return model.fit_predict(matrix)

    k5_labels = labels_at(5)
    k2_labels = labels_at(2)
    k5_crosstab = pd.crosstab(
        pd.Series(k5_labels, name="cluster"),
        category_values.rename("category"),
    )
    k2_crosstab = pd.crosstab(
        pd.Series(k2_labels, name="cluster"),
        category_values.rename("category"),
    )

    manifest_rows = []
    for feature in BASELINE_FEATURES + list(language_matrix.columns):
        if feature in variant.drop_columns:
            if feature in CAPPED_COLUMNS:
                reason = "API-capped count"
            elif feature in CAPPED_DERIVED:
                reason = "derived from API-capped feature"
            elif feature in REDUNDANT_COLUMNS:
                reason = "redundant / constant"
            elif feature in RARE_LANGUAGE_COLUMNS:
                reason = "rare language category (<10 repositories)"
            elif feature in LOW_INFORMATION_COLUMNS:
                reason = "near-constant binary"
            else:
                reason = "dropped"
            action = "dropped"
        elif feature in log_columns:
            action = "retained + log1p"
            reason = "skewness > 1.0 and non-negative"
        elif feature in language_matrix.columns:
            action = "retained"
            reason = "language one-hot"
        else:
            action = "retained"
            reason = ""
        manifest_rows.append(
            {
                "variant": variant.key,
                "feature": feature,
                "action": action,
                "reason": reason,
            }
        )

    return {
        "key": variant.key,
        "label": variant.label,
        "description": variant.description,
        "drop_columns": sorted(variant.drop_columns),
        "log_transform": variant.log_transform,
        "log_columns": log_columns,
        "n_input_features": int(frame.shape[1]),
        "input_features": list(frame.columns),
        "pca_components": int(pca.n_components_),
        "pca_explained_variance": float(
            pca.explained_variance_ratio_.sum()
        ),
        "scaler_input_features": int(scaler.n_features_in_),
        "category_separation": category_separation,
        "k_rows": rows,
        "best_silhouette": {
            "k": int(best_silhouette["k"]),
            "value": float(best_silhouette["silhouette"]),
        }
        if best_silhouette
        else None,
        "best_davies_bouldin": {
            "k": int(best_davies["k"]),
            "value": float(best_davies["davies_bouldin"]),
        }
        if best_davies
        else None,
        "best_calinski_harabasz": {
            "k": int(best_calinski["k"]),
            "value": float(best_calinski["calinski_harabasz"]),
        }
        if best_calinski
        else None,
        "k5": {
            "silhouette": float(k5_row["silhouette"]),
            "davies_bouldin": float(k5_row["davies_bouldin"]),
            "calinski_harabasz": float(k5_row["calinski_harabasz"]),
            "cluster_sizes": k5_row["cluster_sizes"],
            "cluster_sizes_text": k5_row["cluster_sizes_text"],
            "min_cluster_size": int(k5_row["min_cluster_size"]),
            "ari_vs_category": float(k5_row["ari_vs_category"]),
            "nmi_vs_category": float(k5_row["nmi_vs_category"]),
        },
        "stability": stability,
        "k5_crosstab": k5_crosstab.to_dict(orient="split"),
        "k2_crosstab": k2_crosstab.to_dict(orient="split"),
        "manifest": manifest_rows,
        "_frame": frame,  # internal only; removed before JSON serialization
    }


# ---------------------------------------------------------------------------
# Checked-in anchor
# ---------------------------------------------------------------------------
def evaluate_checked_in_baseline(
    category_codes: np.ndarray,
) -> dict[str, Any] | None:
    if not CHECKED_IN_FEATURE_DATASET.exists():
        return None
    frame = pd.read_csv(CHECKED_IN_FEATURE_DATASET)
    matrix = frame.to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        return None
    anchor_category_codes = (
        category_codes
        if len(category_codes) == len(matrix)
        else np.zeros(len(matrix), dtype=int)
    )
    rows = evaluate_k_sweep(
        matrix, anchor_category_codes, "checked_in_baseline"
    )
    best_silhouette = best_row(rows, "silhouette", maximize=True)
    best_davies = best_row(rows, "davies_bouldin", maximize=False)
    best_calinski = best_row(rows, "calinski_harabasz", maximize=True)
    k5_row = next((row for row in rows if int(row.get("k", -1)) == 5), None)

    stored_labels = None
    if CHECKED_IN_CLUSTERED_DATASET.exists():
        clustered = pd.read_csv(CHECKED_IN_CLUSTERED_DATASET)
        if "cluster" in clustered.columns and len(clustered) == len(frame):
            stored_labels = clustered["cluster"].to_numpy(dtype=int)

    model = KMeans(
        n_clusters=5, random_state=RANDOM_STATE, n_init=N_INIT
    )
    k5_labels = model.fit_predict(matrix)

    return {
        "available": True,
        "path": _rel(CHECKED_IN_FEATURE_DATASET),
        "n_rows": int(frame.shape[0]),
        "n_components": int(frame.shape[1]),
        "k_rows": rows,
        "best_silhouette": {
            "k": int(best_silhouette["k"]),
            "value": float(best_silhouette["silhouette"]),
        }
        if best_silhouette
        else None,
        "best_davies_bouldin": {
            "k": int(best_davies["k"]),
            "value": float(best_davies["davies_bouldin"]),
        }
        if best_davies
        else None,
        "best_calinski_harabasz": {
            "k": int(best_calinski["k"]),
            "value": float(best_calinski["calinski_harabasz"]),
        }
        if best_calinski
        else None,
        "k5": {
            "silhouette": float(k5_row["silhouette"]),
            "davies_bouldin": float(k5_row["davies_bouldin"]),
            "calinski_harabasz": float(k5_row["calinski_harabasz"]),
            "cluster_sizes": k5_row["cluster_sizes"],
            "cluster_sizes_text": k5_row["cluster_sizes_text"],
        }
        if k5_row
        else None,
        "stored_labels_available": stored_labels is not None,
        "kmeans_k5_matches_stored_labels": (
            bool(np.array_equal(k5_labels, stored_labels))
            if stored_labels is not None
            else None
        ),
        "kmeans_k5_ari_vs_stored_labels": (
            float(adjusted_rand_score(stored_labels, k5_labels))
            if stored_labels is not None
            else None
        ),
    }


def compare_reconstruction(
    baseline_matrix: np.ndarray,
    checked_in: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if checked_in is None:
        return None
    checked_frame = pd.read_csv(CHECKED_IN_FEATURE_DATASET)
    checked_matrix = checked_frame.to_numpy(dtype=float)
    if baseline_matrix.shape != checked_matrix.shape:
        return {
            "comparable": False,
            "reason": (
                f"shape mismatch: reconstructed {baseline_matrix.shape}, "
                f"checked-in {checked_matrix.shape}"
            ),
        }

    differences = np.abs(baseline_matrix - checked_matrix)
    correlations = [
        float(np.corrcoef(baseline_matrix[:, index], checked_matrix[:, index])[0, 1])
        for index in range(baseline_matrix.shape[1])
    ]
    baseline_labels = KMeans(
        n_clusters=5, random_state=RANDOM_STATE, n_init=N_INIT
    ).fit_predict(baseline_matrix)
    checked_labels = KMeans(
        n_clusters=5, random_state=RANDOM_STATE, n_init=N_INIT
    ).fit_predict(checked_matrix)
    return {
        "comparable": True,
        "max_abs_pc_difference": float(differences.max()),
        "mean_abs_pc_difference": float(differences.mean()),
        "min_per_pc_correlation": float(min(correlations)),
        "k5_labels_identical": bool(np.array_equal(baseline_labels, checked_labels)),
        "k5_labels_ari": float(adjusted_rand_score(checked_labels, baseline_labels)),
        "k5_labels_agreement": float(np.mean(baseline_labels == checked_labels)),
    }


# ---------------------------------------------------------------------------
# Summaries and rankings
# ---------------------------------------------------------------------------
def summarize_variants(
    results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for result in results:
        stability = result["stability"]["summary"]
        summaries.append(
            {
                "variant": result["key"],
                "label": result["label"],
                "n_input_features": result["n_input_features"],
                "pca_components": result["pca_components"],
                "pca_explained_variance": result["pca_explained_variance"],
                "best_silhouette": result["best_silhouette"]["value"],
                "best_silhouette_k": result["best_silhouette"]["k"],
                "best_davies_bouldin": result["best_davies_bouldin"]["value"],
                "best_davies_bouldin_k": result["best_davies_bouldin"]["k"],
                "best_calinski_harabasz": result["best_calinski_harabasz"]["value"],
                "best_calinski_harabasz_k": result["best_calinski_harabasz"]["k"],
                "k5_silhouette": result["k5"]["silhouette"],
                "k5_davies_bouldin": result["k5"]["davies_bouldin"],
                "k5_calinski_harabasz": result["k5"]["calinski_harabasz"],
                "k5_cluster_sizes": result["k5"]["cluster_sizes_text"],
                "k5_min_cluster_size": result["k5"]["min_cluster_size"],
                "k5_ari_vs_category": result["k5"]["ari_vs_category"],
                "k5_stability_mean_ari": stability["ari_vs_reference_mean"],
                "k5_stability_ari_std": stability["ari_vs_reference_std"],
                "k5_stability_min_ari": stability["ari_vs_reference_min"],
                "k5_stability_pairwise_ari_mean": stability["pairwise_ari_mean"],
                "k5_stability_identical_runs": stability[
                    "identical_partition_runs"
                ],
                "k5_stability_unique_partitions": stability["unique_partitions"],
                "k5_stability_silhouette_mean": stability["silhouette_mean"],
                "k5_stability_silhouette_std": stability["silhouette_std"],
                "category_silhouette": result["category_separation"][
                    "category_silhouette"
                ],
            }
        )
    return summaries


def build_rankings(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    criteria = [
        ("best_silhouette", True),
        ("best_davies_bouldin", False),
        ("best_calinski_harabasz", True),
        ("k5_silhouette", True),
        ("k5_davies_bouldin", False),
        ("k5_calinski_harabasz", True),
        ("k5_stability_mean_ari", True),
    ]
    rank_frame = pd.DataFrame({"variant": [s["variant"] for s in summaries]})
    for key, higher_is_better in criteria:
        values = pd.Series(
            [s[key] for s in summaries],
            index=[s["variant"] for s in summaries],
            dtype=float,
        )
        rank_frame[key + "_rank"] = rank_frame["variant"].map(
            values.rank(ascending=not higher_is_better, method="min")
        )

    rank_columns = [key + "_rank" for key, _ in criteria]
    rank_frame["mean_rank"] = rank_frame[rank_columns].mean(axis=1)
    rank_frame["criteria_won"] = (rank_frame[rank_columns] == 1).sum(axis=1)
    return rank_frame.sort_values(
        ["mean_rank", "criteria_won"], ascending=[True, False]
    ).reset_index(drop=True)


def pick_recommendations(
    summaries: list[dict[str, Any]], rankings: pd.DataFrame
) -> dict[str, Any]:
    by_variant = {summary["variant"]: summary for summary in summaries}
    best_overall = rankings.iloc[0]["variant"]
    k5_columns = [
        "k5_silhouette_rank",
        "k5_davies_bouldin_rank",
        "k5_calinski_harabasz_rank",
        "k5_stability_mean_ari_rank",
    ]
    k5_ranked = rankings.assign(
        k5_mean_rank=rankings[k5_columns].mean(axis=1)
    ).sort_values(["k5_mean_rank", "criteria_won"], ascending=[True, False])
    best_k5 = k5_ranked.iloc[0]["variant"]
    best_separation = max(
        summaries, key=lambda summary: summary["best_silhouette"]
    )["variant"]
    best_stability = max(
        summaries, key=lambda summary: summary["k5_stability_mean_ari"]
    )["variant"]
    return {
        "best_multi_criteria": best_overall,
        "best_k5_multi_criteria": best_k5,
        "best_separation": best_separation,
        "best_stability": best_stability,
        "summary_by_variant": by_variant,
    }


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def print_feature_audit(
    audit: pd.DataFrame,
    redundancy: pd.DataFrame,
    data_quality: dict[str, Any],
    reference_date_text: str = REFERENCE_DATE_TEXT,
) -> None:
    print_header("2. FEATURE AUDIT")
    print(
        f"Reference date: {reference_date_text}.\n"
        "Engineered features are rebuilt by the shared feature transformer. "
        "No production files are written.\n"
    )

    top_skew = audit.dropna(subset=["skew"]).sort_values(
        "skew", ascending=False
    ).head(12)
    print("Most right-skewed non-binary features:")
    print_table(
        ["Feature", "Skew", "Kurtosis", "IQR outliers", "Max"],
        [
            [
                row.feature,
                _fmt(row.skew),
                _fmt(row.kurtosis),
                _fmt(row.iqr_outliers),
                _fmt(row.max, 2),
            ]
            for row in top_skew.itertuples()
        ],
        aligns=["left", "right", "right", "right", "right"],
    )

    print("\nExact / near redundancy and strong correlations (|r| or |rho| >= 0.95):")
    if redundancy.empty:
        print("  (none)")
    else:
        print_table(
            ["Feature A", "Feature B", "Pearson", "Spearman", "Relationship"],
            [
                [
                    row.feature_a,
                    row.feature_b,
                    _fmt(row.pearson),
                    _fmt(row.spearman),
                    row.relationship,
                ]
                for row in redundancy.itertuples()
            ],
            aligns=["left", "left", "right", "right", "left"],
        )

    print("\nData-quality diagnostics:")
    print(
        f"  Repositories                  : {data_quality['repositories']}"
    )
    print(
        f"  Missing values                : {data_quality['missing_values']}"
    )
    print(
        "  Duplicate owner/repository    : "
        f"{data_quality['duplicate_owner_repository']}"
    )
    print(
        "  stars == watchers             : "
        f"{data_quality['stars_equal_watchers']}/"
        f"{data_quality['repositories']}"
    )
    print(
        f"  Archived repositories         : {data_quality['archived_repositories']}"
    )
    print(
        f"  Disabled repositories         : {data_quality['disabled_repositories']}"
    )
    print(
        "  Latest updated_at             : "
        f"{data_quality['date_ranges']['updated_at_max']}"
    )

    print("\n  GitHub API page caps (default per_page=30):")
    for column, info in data_quality["github_page_caps"].items():
        print(
            f"    {column:<14}: max={info['max_observed']}, "
            f"at_cap={info['count_at_cap_30']} "
            f"({info['share_at_cap'] * 100:.1f}% of repositories)"
        )

    print("\n  Zero counts (possible missing/failed subresource calls):")
    for column, count in data_quality["zero_counts"].items():
        print(f"    {column:<14}: {count}")

    print("\n  Source category counts and median popularity:")
    print_table(
        ["Category", "Count", "Median stars", "Median forks", "Median contributors"],
        [
            [
                category,
                data_quality["category_counts"].get(category, 0),
                _fmt(values["stars"], 0),
                _fmt(values["forks"], 0),
                _fmt(values["contributors"], 0),
            ]
            for category, values in data_quality[
                "category_median_popularity"
            ].items()
        ],
        aligns=["left", "right", "right", "right", "right"],
    )
    print(
        "\n  Categories are sampling strata, not ground-truth labels. They are "
        "strongly correlated with\n  popularity/activity and are not used as "
        "model features."
    )


def print_variant_manifest(results: list[dict[str, Any]]) -> None:
    print_header("3. FEATURE VARIANTS")
    print(
        "Each variant is rebuilt independently from processed_dataset.csv and "
        "then standardized and reduced\nwith PCA(n_components=0.95, "
        "random_state=42). Log1p is applied before scaling to non-negative\n"
        "non-binary features with skewness > 1.0.\n"
    )
    print_table(
        [
            "Variant",
            "Label",
            "Input features",
            "Log1p columns",
            "Dropped columns",
            "PCA components",
            "Cumulative EVR",
        ],
        [
            [
                result["key"],
                result["label"],
                result["n_input_features"],
                len(result["log_columns"]),
                len(result["drop_columns"]),
                result["pca_components"],
                _fmt(result["pca_explained_variance"]),
            ]
            for result in results
        ],
        aligns=["left", "left", "right", "right", "right", "right", "right"],
    )
    for result in results:
        print(f"\n  {result['key']}: {result['description']}")
        if result["drop_columns"]:
            print(f"    Dropped: {', '.join(result['drop_columns'])}")
        if result["log_columns"]:
            print(f"    Log1p  : {', '.join(result['log_columns'])}")


def print_k_sweeps(results: list[dict[str, Any]]) -> None:
    print_header("4. K-MEANS K=2..10 BY VARIANT")
    print(
        "Configuration: random_state=42, n_init=20, evaluated on each variant's "
        "own PCA space.\nMetrics are not strictly comparable across different "
        "PCA dimensionalities; see the equal-dimension\nsensitivity check in "
        "section 7.\n"
    )
    for result in results:
        print(f"\n{result['key']} - {result['label']}")
        print(
            f"  {result['n_input_features']} input features -> "
            f"{result['pca_components']} PCs, cumulative EVR "
            f"{_fmt(result['pca_explained_variance'])}"
        )
        print_table(
            [
                "K",
                "Inertia",
                "Silhouette",
                "Davies-Bouldin",
                "Calinski-Harabasz",
                "Cluster sizes",
                "ARI vs category",
            ],
            [
                [
                    row["k"],
                    _fmt(row["inertia"], 2),
                    _fmt(row["silhouette"]),
                    _fmt(row["davies_bouldin"]),
                    _fmt(row["calinski_harabasz"], 2),
                    row.get("cluster_sizes_text", "n/a"),
                    _fmt(row["ari_vs_category"]),
                ]
                for row in result["k_rows"]
            ],
            aligns=["right", "right", "right", "right", "right", "left", "right"],
        )


def print_summary_table(summaries: list[dict[str, Any]]) -> None:
    print_header("5. VARIANT SUMMARY")
    print_table(
        [
            "Variant",
            "Feat",
            "PCs",
            "Best sil (K)",
            "Best DB (K)",
            "Best CH (K)",
            "K=5 sil",
            "K=5 DB",
            "K=5 CH",
            "K=5 sizes",
            "K=5 ARI stab",
        ],
        [
            [
                summary["variant"],
                summary["n_input_features"],
                summary["pca_components"],
                f"{_fmt(summary['best_silhouette'])} ({summary['best_silhouette_k']})",
                f"{_fmt(summary['best_davies_bouldin'])} ({summary['best_davies_bouldin_k']})",
                f"{_fmt(summary['best_calinski_harabasz'], 2)} ({summary['best_calinski_harabasz_k']})",
                _fmt(summary["k5_silhouette"]),
                _fmt(summary["k5_davies_bouldin"]),
                _fmt(summary["k5_calinski_harabasz"], 2),
                summary["k5_cluster_sizes"],
                _fmt(summary["k5_stability_mean_ari"]),
            ]
            for summary in summaries
        ],
        aligns=[
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "left",
            "right",
        ],
    )
    print(
        "\nInertia is not used for selection because it decreases monotonically "
        "with K. Best sil/DB/CH are\nthe best values across K=2..10 for that "
        "variant and metric, not a single agreed K."
    )


def print_rankings(
    rankings: pd.DataFrame, recommendations: dict[str, Any]
) -> None:
    print_header("6. MULTI-CRITERIA RANKING (descriptive only)")
    print(
        "Ranks are computed across variants for each criterion (1 = best). "
        "Mean rank is a descriptive\nconsensus, not a statistical test and not "
        "a substitute for reporting each metric.\n"
    )
    print_table(
        [
            "Variant",
            "Best sil",
            "Best DB",
            "Best CH",
            "K=5 sil",
            "K=5 DB",
            "K=5 CH",
            "K=5 stability",
            "Mean rank",
            "Wins",
        ],
        [
            [
                row.variant,
                _fmt(row.best_silhouette_rank, 1),
                _fmt(row.best_davies_bouldin_rank, 1),
                _fmt(row.best_calinski_harabasz_rank, 1),
                _fmt(row.k5_silhouette_rank, 1),
                _fmt(row.k5_davies_bouldin_rank, 1),
                _fmt(row.k5_calinski_harabasz_rank, 1),
                _fmt(row.k5_stability_mean_ari_rank, 1),
                _fmt(row.mean_rank, 2),
                int(row.criteria_won),
            ]
            for row in rankings.itertuples()
        ],
        aligns=[
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
        ],
    )
    print(
        "\n  Best multi-criteria variant : "
        f"{recommendations['best_multi_criteria']}"
    )
    print(
        "  Best K=5 multi-criteria      : "
        f"{recommendations['best_k5_multi_criteria']}"
    )
    print(
        "  Best separation (best sil)   : "
        f"{recommendations['best_separation']}"
    )
    print(
        "  Best K=5 seed stability      : "
        f"{recommendations['best_stability']}"
    )


def print_equal_dimension(rows: list[dict[str, Any]]) -> None:
    print_header("7. EQUAL-DIMENSION SENSITIVITY (K=5)")
    print(
        "The primary comparison uses PCA(0.95), which yields different "
        "dimensionalities. This check\nre-projects every variant onto the same "
        "number of PCA components and re-runs K=5.\n"
    )
    print_table(
        [
            "Variant",
            "PCs",
            "Silhouette",
            "Davies-Bouldin",
            "Calinski-Harabasz",
            "Cluster sizes",
            "ARI vs category",
        ],
        [
            [
                row["variant"],
                row["n_components"],
                _fmt(row["silhouette"]),
                _fmt(row["davies_bouldin"]),
                _fmt(row["calinski_harabasz"], 2),
                _sizes_text(row["cluster_sizes"]),
                _fmt(row["ari_vs_category"]),
            ]
            for row in rows
        ],
        aligns=["left", "right", "right", "right", "right", "left", "right"],
    )


def print_stability(summaries: list[dict[str, Any]]) -> None:
    print_header("8. K=5 SEED STABILITY")
    print(
        f"Seeds: {len(STABILITY_SEEDS)} (reference seed = {RANDOM_STATE}), "
        f"n_init={N_INIT}. ARI compares each run\nto the seed-42 reference; "
        "pairwise ARI compares all pairs. This varies initialization only, "
        "not data\nor time.\n"
    )
    print_table(
        [
            "Variant",
            "Sil mean",
            "Sil std",
            "ARI mean",
            "ARI std",
            "ARI min",
            "Pairwise ARI",
            "Identical",
            "Unique",
        ],
        [
            [
                summary["variant"],
                _fmt(summary["k5_stability_silhouette_mean"]),
                _fmt(summary["k5_stability_silhouette_std"]),
                _fmt(summary["k5_stability_mean_ari"]),
                _fmt(summary["k5_stability_ari_std"]),
                _fmt(summary["k5_stability_min_ari"]),
                _fmt(summary["k5_stability_pairwise_ari_mean"]),
                f"{summary['k5_stability_identical_runs']}/{len(STABILITY_SEEDS)}",
                summary["k5_stability_unique_partitions"],
            ]
            for summary in summaries
        ],
        aligns=[
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
        ],
    )
    print(
        "\nLimitations: this holds the data, features, PCA, and K fixed. It is "
        "not a bootstrap, sampling, or\ntemporal stability test. High ARI means "
        "the optimizer is consistent, not that the clusters are meaningful."
    )


def print_category_diagnostics(
    results: list[dict[str, Any]],
    data_quality: dict[str, Any],
    selected_variant: str,
) -> None:
    print_header("9. CATEGORY DIAGNOSTICS (DESCRIPTIVE ONLY)")
    print(
        "The curated category column is not a model feature and is not "
        f"ground truth. It was used to build the\n"
        f"{data_quality['repositories']}-repository sample and is "
        "strongly correlated with popularity/activity. ARI/NMI below only "
        "describe\nhow closely a clustering happens to recover those sampling "
        "strata.\n"
    )
    print_table(
        [
            "Variant",
            "Category silhouette",
            "K=5 ARI vs category",
            "K=5 NMI vs category",
        ],
        [
            [
                result["key"],
                _fmt(result["category_separation"]["category_silhouette"]),
                _fmt(result["k5"]["ari_vs_category"]),
                _fmt(result["k5"]["nmi_vs_category"]),
            ]
            for result in results
        ],
        aligns=["left", "right", "right", "right"],
    )

    baseline = next(
        (result for result in results if result["key"] == "V0_baseline"), None
    )
    selected = next(
        (result for result in results if result["key"] == selected_variant), None
    )
    if baseline is not None:
        print("\nBaseline K=5 cluster x category:")
        _print_crosstab(baseline["k5_crosstab"])
    if selected is not None and selected is not baseline:
        print(f"\n{selected_variant} K=5 cluster x category:")
        _print_crosstab(selected["k5_crosstab"])

    print("\nK=2 category composition (to explain the separation/stability trade-off):")
    for result in [baseline, selected]:
        if result is None:
            continue
        print(f"\n  {result['key']} K=2:")
        _print_crosstab(result["k2_crosstab"])


def _print_crosstab(payload: dict[str, Any]) -> None:
    index = payload.get("index", [])
    columns = payload.get("columns", [])
    data = payload.get("data", [])
    rows = []
    for label, values in zip(index, data):
        rows.append([label] + list(values))
    print_table(
        ["Cluster"] + [str(column) for column in columns],
        rows,
        aligns=["right"] + ["right"] * len(columns),
    )


def print_recommendation(
    recommendations: dict[str, Any],
    summaries: list[dict[str, Any]],
    repository_count: int = 250,
) -> None:
    print_header("11. RECOMMENDATION AND TRADE-OFFS")
    by_variant = {summary["variant"]: summary for summary in summaries}
    best_k5 = recommendations["best_k5_multi_criteria"]
    best_k5_summary = by_variant[best_k5]
    baseline = by_variant.get("V0_baseline")

    print(
        f"Most promising variant for the deployed K=5 use case: {best_k5} "
        f"({best_k5_summary['label']})."
    )
    print(
        f"  K=5 silhouette       : {_fmt(best_k5_summary['k5_silhouette'])}"
        f"\n  K=5 Davies-Bouldin   : {_fmt(best_k5_summary['k5_davies_bouldin'])}"
        f"\n  K=5 Calinski-Harabasz: {_fmt(best_k5_summary['k5_calinski_harabasz'], 2)}"
        f"\n  K=5 cluster sizes    : {best_k5_summary['k5_cluster_sizes']}"
        f"\n  K=5 stability ARI    : "
        f"{_fmt(best_k5_summary['k5_stability_mean_ari'])} "
        f"(min {_fmt(best_k5_summary['k5_stability_min_ari'])}, "
        f"{best_k5_summary['k5_stability_identical_runs']}/"
        f"{len(STABILITY_SEEDS)} identical)"
    )
    if baseline is not None:
        print(
            "\nCompared with the baseline:"
            f"\n  Silhouette       : {_fmt(baseline['k5_silhouette'])} -> "
            f"{_fmt(best_k5_summary['k5_silhouette'])}"
            f"\n  Davies-Bouldin   : {_fmt(baseline['k5_davies_bouldin'])} -> "
            f"{_fmt(best_k5_summary['k5_davies_bouldin'])}"
            f"\n  Calinski-Harabasz: {_fmt(baseline['k5_calinski_harabasz'], 2)} -> "
            f"{_fmt(best_k5_summary['k5_calinski_harabasz'], 2)}"
            f"\n  ARI stability    : "
            f"{_fmt(baseline['k5_stability_mean_ari'])} -> "
            f"{_fmt(best_k5_summary['k5_stability_mean_ari'])}"
        )

    print(
        "\nTrade-offs and caveats:"
        f"\n  - The K=5 silhouette is still below 0.25, so the structure remains "
        "weak by the usual rule of thumb."
        "\n  - Log1p compresses the extreme high-activity outliers. The variant "
        "with the strongest K=2 separation is"
        f" {recommendations['best_separation']}, not the K=5 winner."
        "\n  - Dropping capped features discards some community/release/branch "
        "signal; fix GitHub pagination before relying on those signals."
        "\n  - The reference date is resolved from snapshot_timestamp for fresh "
        "datasets and from the legacy fixed anchor for older datasets."
        "\n  - This is still an in-sample evaluation: PCA and KMeans are fit on "
        f"all {repository_count} repositories."
        "\n  - Categories are sampling strata, so category ARI is descriptive, "
        "not validation."
    )
    print(
        "\nNo production artifacts, prediction code, API code, frontend code, "
        "or training scripts were modified."
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_outputs(
    payload: dict[str, Any],
    audit: pd.DataFrame,
    redundancy: pd.DataFrame,
    k_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    equal_dimension_rows: list[dict[str, Any]],
    stability_rows: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
    rankings: pd.DataFrame,
    crosstab_rows: list[dict[str, Any]],
    output_dir: Path = RESULTS_DIR,
) -> list[Path]:
    written: list[Path] = []
    try:
        output_dir.mkdir(parents=True, exist_ok=True)

        def write_csv(name: str, frame: pd.DataFrame) -> None:
            path = output_dir / name
            frame.to_csv(path, index=False)
            written.append(path)

        write_csv("feature_audit.csv", audit)
        write_csv("redundancy_report.csv", redundancy)
        write_csv("k_selection_by_variant.csv", pd.DataFrame(k_rows))
        write_csv("variant_summary.csv", pd.DataFrame(summary_rows))
        write_csv(
            "equal_dimension_k5.csv", pd.DataFrame(equal_dimension_rows)
        )
        write_csv("stability_by_variant.csv", pd.DataFrame(stability_rows))
        write_csv("variant_feature_manifest.csv", pd.DataFrame(manifest_rows))
        write_csv("variant_rankings.csv", rankings)
        write_csv("category_crosstabs.csv", pd.DataFrame(crosstab_rows))

        json_path = output_dir / "experiment_results.json"
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=_json_default)
        written.append(json_path)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        timestamped = output_dir / f"experiment_results_{timestamp}.json"
        with open(timestamped, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=_json_default)
        written.append(timestamped)
    except Exception as exc:  # pragma: no cover - defensive
        print(
            f"\nWarning: could not write all result files: "
            f"{type(exc).__name__}: {exc}"
        )
        return written

    print("\nResults saved:")
    for path in written:
        print(f"  - {_rel(path)}")
    return written


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run OSRA V0-V7 feature-engineering experiments."
    )
    parser.add_argument(
        "--input-dataset",
        "--input",
        dest="input_dataset",
        type=Path,
        default=PROCESSED_DATASET,
        help=(
            "Processed dataset CSV. Defaults to "
            "ml/data/processed/processed_dataset.csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Result directory. With --input-dataset, a timestamped fresh-data "
            "subdirectory is used by default."
        ),
    )
    args = parser.parse_args()

    input_dataset = args.input_dataset.resolve()
    explicit_fresh_input = input_dataset != PROCESSED_DATASET.resolve()

    print_header("OSRA FEATURE ENGINEERING AND DATA QUALITY EXPERIMENTS")
    print(
        "Read-only experiment. Production training code, model artifacts, API "
        "code, and frontend code are not modified.\n"
    )
    print(f"Python  : {sys.version.split()[0]}")
    print(f"pandas  : {pd.__version__}")
    print(f"numpy   : {np.__version__}")
    print(f"sklearn : {sklearn.__version__}")
    print(f"Input dataset: {_rel(input_dataset)}")

    try:
        processed = load_processed_dataset(input_dataset)
    except ExperimentError as exc:
        print(f"\nERROR: {exc}")
        return 1

    reference_date = resolve_reference_timestamp(processed)
    reference_date_text = reference_date.isoformat()
    engineered = engineer_features(processed, reference_timestamp=reference_date)

    numeric_matrix = engineered[BASELINE_FEATURES]
    if not np.isfinite(numeric_matrix.to_numpy(dtype=float)).all():
        print("\nERROR: Engineered numeric feature matrix contains NaN or infinity.")
        return 1

    collection_metadata_present = [
        column
        for column in (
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
        )
        if column in numeric_matrix.columns
    ]
    if collection_metadata_present:
        print(
            "\nERROR: Collection metadata entered the numeric feature matrix: "
            + ", ".join(collection_metadata_present)
        )
        return 1

    if args.output_dir is not None:
        output_dir = args.output_dir.resolve()
    elif explicit_fresh_input:
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = RESULTS_DIR / f"fresh_dataset_{run_stamp}"
    else:
        output_dir = RESULTS_DIR

    language_matrix = build_language_matrix(engineered)
    category_values = processed["category"].astype("category")
    category_codes = category_values.cat.codes.to_numpy()

    audit = build_feature_audit(engineered, language_matrix)
    redundancy = build_redundancy_report(engineered)
    data_quality = build_data_quality_summary(processed)

    print_header("1. DATASET AND REPRODUCIBILITY")
    print(f"Processed dataset        : {_rel(input_dataset)}")
    print(f"Repositories             : {data_quality['repositories']}")
    print(
        "Baseline feature count   : "
        f"{len(BASELINE_FEATURES)} numeric/engineered + "
        f"{language_matrix.shape[1]} language one-hots = "
        f"{len(BASELINE_FEATURES) + language_matrix.shape[1]}"
    )
    print(f"Reference date           : {reference_date_text}")
    print(f"Numeric engineered matrix: {numeric_matrix.shape}")
    print(
        "Collection metadata excluded: "
        f"{not bool(collection_metadata_present)}"
    )

    print_feature_audit(
        audit, redundancy, data_quality, reference_date_text
    )

    results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        results.append(
            run_variant(
                variant,
                engineered,
                language_matrix,
                category_codes,
                category_values,
            )
        )

    print_variant_manifest(results)
    print_k_sweeps(results)

    summaries = summarize_variants(results)
    rankings = build_rankings(summaries)
    recommendations = pick_recommendations(summaries, rankings)

    checked_in = evaluate_checked_in_baseline(category_codes)
    baseline_result = next(
        result for result in results if result["key"] == "V0_baseline"
    )
    reconstruction = compare_reconstruction(
        baseline_result["_frame"].pipe(
            lambda frame: fit_pca(frame)[2]
        ),
        checked_in,
    )

    print_summary_table(summaries)
    print_rankings(rankings, recommendations)

    # Equal-dimension sensitivity uses the smallest primary PCA dimensionality
    # across all variants, so every variant is compared on the same footing.
    equal_dimension = min(result["pca_components"] for result in results)
    equal_dimension_rows = []
    for result in results:
        row = evaluate_equal_dimension(
            result["_frame"], equal_dimension, category_codes
        )
        row["variant"] = result["key"]
        equal_dimension_rows.append(row)
    print_equal_dimension(equal_dimension_rows)
    print_stability(summaries)
    print_category_diagnostics(
        results, data_quality, recommendations["best_k5_multi_criteria"]
    )
    print_header("10. CHECKED-IN BASELINE ANCHOR")
    if checked_in is None:
        print("Checked-in feature_dataset.csv is unavailable; anchor skipped.")
    else:
        print(
            f"Checked-in PCA matrix   : {_rel(CHECKED_IN_FEATURE_DATASET)} "
            f"({checked_in['n_rows']} x {checked_in['n_components']})"
        )
        print(
            "K=5 silhouette / DB / CH: "
            f"{_fmt(checked_in['k5']['silhouette'])} / "
            f"{_fmt(checked_in['k5']['davies_bouldin'])} / "
            f"{_fmt(checked_in['k5']['calinski_harabasz'], 2)}"
        )
        print(
            "K=5 cluster sizes       : "
            f"{checked_in['k5']['cluster_sizes_text']}"
        )
        print(
            "KMeans(checked-in) matches stored clustered_dataset labels: "
            f"{checked_in['kmeans_k5_matches_stored_labels']} "
            f"(ARI={_fmt(checked_in['kmeans_k5_ari_vs_stored_labels'])})"
        )
        if reconstruction is not None and reconstruction.get("comparable"):
            print(
                "\nReconstructed V0 vs checked-in PCA matrix:"
                f"\n  max abs PC difference   : "
                f"{_fmt(reconstruction['max_abs_pc_difference'])}"
                f"\n  mean abs PC difference  : "
                f"{_fmt(reconstruction['mean_abs_pc_difference'])}"
                f"\n  min per-PC correlation  : "
                f"{_fmt(reconstruction['min_per_pc_correlation'])}"
                f"\n  K=5 labels identical    : "
                f"{reconstruction['k5_labels_identical']}"
                f"\n  K=5 label agreement     : "
                f"{_fmt(reconstruction['k5_labels_agreement'])}"
                f"\n  K=5 label ARI           : "
                f"{_fmt(reconstruction['k5_labels_ari'])}"
            )
        elif reconstruction is not None:
            print(f"\nReconstruction comparison skipped: {reconstruction['reason']}")

    print_recommendation(recommendations, summaries, len(processed))

    # Strip internal frames before serialization.
    for result in results:
        result.pop("_frame", None)

    k_rows = [
        row for result in results for row in result["k_rows"]
    ] + (checked_in["k_rows"] if checked_in else [])

    stability_rows = []
    for result in results:
        summary = result["stability"]["summary"]
        stability_rows.append(
            {
                "variant": result["key"],
                "k": result["stability"]["k"],
                "seeds": len(result["stability"]["seeds"]),
                "reference_seed": result["stability"]["reference_seed"],
                "silhouette_mean": summary["silhouette_mean"],
                "silhouette_std": summary["silhouette_std"],
                "inertia_mean": summary["inertia_mean"],
                "inertia_std": summary["inertia_std"],
                "ari_vs_reference_mean": summary["ari_vs_reference_mean"],
                "ari_vs_reference_std": summary["ari_vs_reference_std"],
                "ari_vs_reference_min": summary["ari_vs_reference_min"],
                "pairwise_ari_mean": summary["pairwise_ari_mean"],
                "pairwise_ari_min": summary["pairwise_ari_min"],
                "identical_partition_runs": summary["identical_partition_runs"],
                "unique_partitions": summary["unique_partitions"],
            }
        )

    manifest_rows = [
        row for result in results for row in result["manifest"]
    ]

    crosstab_rows = []
    for result in results:
        for k, payload in (("k5", result["k5_crosstab"]), ("k2", result["k2_crosstab"])):
            columns = payload.get("columns", [])
            for cluster, values in zip(payload.get("index", []), payload.get("data", [])):
                for category, count in zip(columns, values):
                    crosstab_rows.append(
                        {
                            "variant": result["key"],
                            "k": k,
                            "cluster": int(cluster),
                            "category": category,
                            "count": int(count),
                        }
                    )

    payload = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": _rel(Path(__file__).resolve()),
            "input_dataset": _rel(input_dataset),
            "output_dir": _rel(output_dir),
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "mode": "read-only feature-engineering experiments",
        },
        "configuration": {
            "reference_date": reference_date_text,
            "reference_date_source": (
                "snapshot_timestamp"
                if "snapshot_timestamp" in processed.columns
                else "default_legacy_anchor"
            ),
            "k_range": list(K_RANGE),
            "random_state": RANDOM_STATE,
            "n_init": N_INIT,
            "pca_variance": PCA_VARIANCE,
            "stability_k": STABILITY_K,
            "stability_seeds": [int(seed) for seed in STABILITY_SEEDS],
            "equal_dimension_components": int(equal_dimension),
            "log1p_rule": (
                "non-binary, minimum >= 0, skewness > 1.0; applied before "
                "StandardScaler"
            ),
        },
        "dataset": {
            **data_quality,
            "snapshot_timestamps": (
                sorted(
                    str(value)
                    for value in processed["snapshot_timestamp"].dropna().unique()
                )
                if "snapshot_timestamp" in processed.columns
                else []
            ),
            "numeric_engineered_columns": int(numeric_matrix.shape[1]),
            "numeric_feature_matrix_finite": bool(
                np.isfinite(numeric_matrix.to_numpy(dtype=float)).all()
            ),
            "collection_metadata_in_feature_matrix": collection_metadata_present,
        },
        "feature_audit": audit.to_dict(orient="records"),
        "redundancy_report": redundancy.to_dict(orient="records"),
        "variants": results,
        "variant_summary": summaries,
        "variant_rankings": rankings.to_dict(orient="records"),
        "recommendations": {
            key: value
            for key, value in recommendations.items()
            if key != "summary_by_variant"
        },
        "equal_dimension_sensitivity": equal_dimension_rows,
        "checked_in_baseline": checked_in,
        "reconstruction_comparison": reconstruction,
        "limitations": [
            f"In-sample evaluation: PCA and KMeans are fit on all {len(processed)} rows; "
            "metrics are reported on those same rows.",
            "No train/test split or external validation dataset exists.",
            "K=5 stability varies KMeans initialization only, not data or time.",
            "The reference date comes from the dataset's snapshot_timestamp when "
            "present; legacy datasets use the fixed reconstruction anchor.",
            "Contributors, releases, and branches are censored at 30 by the "
            "current GitHub API collection code.",
            "Curated categories are sampling strata, not ground-truth labels.",
        ],
    }

    save_outputs(
        payload,
        audit,
        redundancy,
        k_rows,
        summaries,
        equal_dimension_rows,
        stability_rows,
        manifest_rows,
        rankings,
        crosstab_rows,
        output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
