"""Read-only evaluation benchmark for the OSRA repository clustering model.

This script audits the checked-in OSRA artifacts and experiments with:

* K-Means for K = 2..10
* Agglomerative (Ward) clustering for K = 2..10
* Gaussian Mixture Models for K = 2..10
* K-Means seed stability for the deployed five-cluster solution

It never writes to the model artifact directory and never changes the
production prediction pipeline. Results are written to
``server/ml/evaluation_results/``.

Run from the ``server`` directory:

    python -m ml.scripts.evaluation_benchmark
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = BASE_DIR / "evaluation_results"

FEATURE_DATASET = PROCESSED_DIR / "feature_dataset.csv"
CLUSTERED_DATASET = PROCESSED_DIR / "clustered_dataset.csv"
PROCESSED_DATASET = PROCESSED_DIR / "processed_dataset.csv"

K_RANGE = range(2, 11)
RANDOM_STATE = 42
N_INIT = 20

STABILITY_K = 5
# Seed 42 is the deployed model's seed; the remaining seeds test initialization
# sensitivity. Thirty runs keeps the benchmark fast and reproducible.
STABILITY_SEEDS = [42] + list(range(0, 29))

GMM_COVARIANCE_TYPE = "full"
GMM_N_INIT = 5
GMM_REG_COVAR = 1e-6
GMM_MAX_ITER = 200

SEPARATOR_WIDTH = 78


class EvaluationError(RuntimeError):
    """A user-facing error that should be printed without a traceback."""


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def print_header(title: str) -> None:
    print("\n" + "=" * SEPARATOR_WIDTH)
    print(title)
    print("=" * SEPARATOR_WIDTH)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def print_table(
    headers: list[str],
    rows: list[list[Any]],
    aligns: list[str] | None = None,
) -> None:
    """Print an ASCII table without requiring an extra dependency."""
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


def _rel(path: Path) -> str:
    """Return a concise path relative to the server directory."""
    try:
        return str(path.relative_to(BASE_DIR.parent)).replace("\\", "/")
    except ValueError:
        return str(path)


def _mean_std(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=0)),
    }


# ---------------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------------
def load_feature_matrix() -> tuple[pd.DataFrame, np.ndarray]:
    if not FEATURE_DATASET.exists():
        raise EvaluationError(
            f"Missing training feature dataset: {_rel(FEATURE_DATASET)}\n"
            "Run the existing feature-engineering stage first, or restore the "
            "checked-in dataset."
        )

    try:
        frame = pd.read_csv(FEATURE_DATASET)
    except Exception as exc:  # pragma: no cover - defensive
        raise EvaluationError(
            f"Could not read {_rel(FEATURE_DATASET)}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    if frame.empty:
        raise EvaluationError(f"Dataset is empty: {_rel(FEATURE_DATASET)}")
    if frame.shape[1] < 2:
        raise EvaluationError(
            f"Dataset must have at least two feature columns, found "
            f"{frame.shape[1]}."
        )
    if frame.shape[0] < 5:
        raise EvaluationError(
            f"Dataset must have at least five rows, found {frame.shape[0]}."
        )

    non_numeric = [
        str(column)
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise EvaluationError(
            "Dataset contains non-numeric feature columns: "
            + ", ".join(non_numeric[:10])
        )

    matrix = frame.to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        bad_rows = int((~np.isfinite(matrix)).any(axis=1).sum())
        raise EvaluationError(
            f"Dataset contains NaN or infinite values in {bad_rows} row(s)."
        )

    return frame, matrix


def load_cluster_labels(row_count: int) -> tuple[np.ndarray | None, str | None]:
    if not CLUSTERED_DATASET.exists():
        return None, f"Missing {_rel(CLUSTERED_DATASET)}; deployed labels unavailable."

    try:
        frame = pd.read_csv(CLUSTERED_DATASET)
    except Exception as exc:
        return None, f"Could not read clustered dataset: {type(exc).__name__}: {exc}"

    if "cluster" not in frame.columns:
        return None, "Clustered dataset has no 'cluster' column."
    if len(frame) != row_count:
        return (
            None,
            f"Clustered dataset has {len(frame)} rows but features have "
            f"{row_count}; labels ignored.",
        )

    labels = frame["cluster"].to_numpy()
    if not np.issubdtype(labels.dtype, np.number):
        return None, "Cluster labels are not numeric."

    return labels.astype(int), None


def collect_dataset_info(
    feature_frame: pd.DataFrame, feature_labels: np.ndarray | None
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "training_feature_dataset": _rel(FEATURE_DATASET),
        "repositories": int(feature_frame.shape[0]),
        "pca_features_used_by_clustering": int(feature_frame.shape[1]),
        "feature_dataset_columns": [str(c) for c in feature_frame.columns],
        "processed_dataset": {"available": False, "path": _rel(PROCESSED_DATASET)},
        "deployed_cluster_labels_available": feature_labels is not None,
    }

    if not PROCESSED_DATASET.exists():
        info["processed_dataset"]["note"] = "File is missing."
        return info

    try:
        processed = pd.read_csv(PROCESSED_DATASET)
    except Exception as exc:
        info["processed_dataset"]["note"] = (
            f"Could not read file: {type(exc).__name__}: {exc}"
        )
        return info

    info["processed_dataset"].update(
        {
            "available": True,
            "rows": int(processed.shape[0]),
            "columns": int(processed.shape[1]),
            "columns_list": [str(c) for c in processed.columns],
            "missing_values": int(processed.isna().sum().sum()),
            "duplicate_owner_repository": (
                int(processed.duplicated(subset=["owner", "repository"]).sum())
                if {"owner", "repository"}.issubset(processed.columns)
                else None
            ),
        }
    )

    if "category" in processed.columns:
        info["processed_dataset"]["category_counts"] = {
            str(key): int(value)
            for key, value in processed["category"].value_counts().items()
        }
    if "language" in processed.columns:
        info["processed_dataset"]["language_counts"] = {
            str(key): int(value)
            for key, value in processed["language"].value_counts().head(12).items()
        }

    if "created_at" in processed.columns:
        created = pd.to_datetime(processed["created_at"], errors="coerce", utc=True)
        if created.notna().any():
            info["processed_dataset"]["created_at_range"] = {
                "min": str(created.min()),
                "max": str(created.max()),
            }
    if "updated_at" in processed.columns:
        updated = pd.to_datetime(processed["updated_at"], errors="coerce", utc=True)
        if updated.notna().any():
            info["processed_dataset"]["updated_at_max"] = str(updated.max())

    caps = {}
    for column in ("contributors", "releases", "branches"):
        if column in processed.columns:
            caps[column] = {
                "max_observed": int(processed[column].max()),
                "count_at_max_30": int((processed[column] >= 30).sum()),
            }
    info["processed_dataset"]["github_page_caps"] = caps

    if {"stars", "watchers"}.issubset(processed.columns):
        info["processed_dataset"]["stars_equal_watchers"] = int(
            (processed["stars"] == processed["watchers"]).sum()
        )
    if "archived" in processed.columns:
        info["processed_dataset"]["archived_repositories"] = int(
            processed["archived"].sum()
        )

    return info


def collect_features_and_artifacts(
    matrix: np.ndarray,
    feature_labels: np.ndarray | None,
) -> dict[str, Any]:
    warnings_by_artifact: dict[str, list[str]] = {}

    def load(name: str) -> Any:
        path = ARTIFACTS_DIR / name
        if not path.exists():
            warnings_by_artifact[name] = [f"Missing file: {_rel(path)}"]
            return None
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                obj = joblib.load(path)
            warnings_by_artifact[name] = [
                f"{warning.category.__name__}: {warning.message}"
                for warning in caught
            ]
            return obj
        except Exception as exc:  # pragma: no cover - defensive
            warnings_by_artifact[name] = [
                f"Load failed: {type(exc).__name__}: {exc}"
            ]
            return None

    scaler = load("scaler.pkl")
    encoder = load("encoder.pkl")
    feature_columns = load("feature_columns.pkl")
    pca = load("pca.pkl")
    kmeans = load("kmeans.pkl")

    info: dict[str, Any] = {
        "feature_dataset_pca_features": int(matrix.shape[1]),
        "artifact_warnings": warnings_by_artifact,
        "pre_pca_feature_count": (
            int(len(feature_columns)) if feature_columns is not None else None
        ),
        "pre_pca_feature_columns": (
            [str(c) for c in feature_columns] if feature_columns is not None else None
        ),
        "scaler": {},
        "encoder": {},
        "pca": {},
        "kmeans": {},
        "consistency_checks": {},
    }

    if scaler is not None:
        info["scaler"] = {
            "type": type(scaler).__name__,
            "n_features_in": int(getattr(scaler, "n_features_in_", -1)),
        }

    if encoder is not None:
        categories = getattr(encoder, "categories_", None)
        info["encoder"] = {
            "type": type(encoder).__name__,
            "categories": (
                [[str(value) for value in category] for category in categories]
                if categories is not None
                else None
            ),
        }

    if pca is not None:
        evr = np.asarray(pca.explained_variance_ratio_, dtype=float)
        info["pca"] = {
            "type": type(pca).__name__,
            "n_features_in": int(getattr(pca, "n_features_in_", -1)),
            "n_components": int(getattr(pca, "n_components_", -1)),
            "explained_variance_ratio": [float(value) for value in evr],
            "cumulative_explained_variance": float(evr.sum()),
            "first_5_cumulative": [float(value) for value in np.cumsum(evr)[:5]],
        }

    if kmeans is not None:
        info["kmeans"] = {
            "type": type(kmeans).__name__,
            "n_clusters": int(getattr(kmeans, "n_clusters", -1)),
            "n_features_in": int(getattr(kmeans, "n_features_in_", -1)),
            "inertia": float(getattr(kmeans, "inertia_", np.nan)),
            "n_init": getattr(kmeans, "n_init", None),
            "random_state": getattr(kmeans, "random_state", None),
            "n_iter": int(getattr(kmeans, "n_iter_", -1)),
        }
        try:
            artifact_labels = np.asarray(kmeans.labels_, dtype=int)
            if feature_labels is not None and len(artifact_labels) == len(feature_labels):
                info["consistency_checks"]["kmeans_labels_match_stored"] = bool(
                    np.array_equal(artifact_labels, feature_labels)
                )
                info["consistency_checks"][
                    "kmeans_labels_ari_vs_stored"
                ] = float(adjusted_rand_score(feature_labels, artifact_labels))
        except Exception as exc:
            info["consistency_checks"]["kmeans_labels_check_error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        try:
            predicted = np.asarray(kmeans.predict(matrix), dtype=int)
            if feature_labels is not None and len(predicted) == len(feature_labels):
                info["consistency_checks"][
                    "kmeans_predict_matches_stored"
                ] = bool(np.array_equal(predicted, feature_labels))
            info["consistency_checks"]["kmeans_predict_n_features_in"] = int(
                getattr(kmeans, "n_features_in_", -1)
            )
        except Exception as exc:
            info["consistency_checks"]["kmeans_predict_error"] = (
                f"{type(exc).__name__}: {exc}"
            )

    if pca is not None:
        info["consistency_checks"]["pca_components_match_dataset"] = bool(
            int(getattr(pca, "n_components_", -1)) == matrix.shape[1]
        )
        if feature_columns is not None:
            info["consistency_checks"][
                "pca_input_matches_feature_columns"
            ] = bool(int(getattr(pca, "n_features_in_", -1)) == len(feature_columns))
    if scaler is not None and feature_columns is not None:
        info["consistency_checks"]["scaler_input_matches_feature_columns"] = bool(
            int(getattr(scaler, "n_features_in_", -1)) == len(feature_columns)
        )

    return info


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def score_labels(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {
        "silhouette": float(silhouette_score(matrix, labels)),
        "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
    }


def cluster_sizes(labels: np.ndarray, requested_k: int) -> list[int]:
    counts = np.bincount(labels, minlength=requested_k)
    return [int(value) for value in counts]


def _valid_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if not str(row.get("status", "")).startswith("failed")
        and row.get("silhouette") is not None
    ]


def best_row(
    rows: list[dict[str, Any]],
    key: str,
    maximize: bool,
    require_clean: bool = False,
) -> dict[str, Any] | None:
    candidates = _valid_rows(rows)
    if require_clean:
        candidates = [row for row in candidates if row.get("status") == "ok"]
    if not candidates:
        return None
    return (
        max(candidates, key=lambda row: row[key])
        if maximize
        else min(candidates, key=lambda row: row[key])
    )


def rank_of(
    rows: list[dict[str, Any]],
    target_k: int,
    key: str,
    higher_is_better: bool,
) -> tuple[int | None, int]:
    """Return (rank, number of comparable values). Ties share a rank."""
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None
        and not str(row.get("status", "")).startswith("failed")
    ]
    target_row = next(
        (
            row
            for row in rows
            if int(row.get("k", -1)) == target_k and row.get(key) is not None
        ),
        None,
    )
    if target_row is None or not values:
        return None, len(values)
    target = float(target_row[key])
    if higher_is_better:
        rank = 1 + sum(value > target for value in values)
    else:
        rank = 1 + sum(value < target for value in values)
    return int(rank), len(values)


# ---------------------------------------------------------------------------
# K selection
# ---------------------------------------------------------------------------
def evaluate_k_selection(matrix: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in K_RANGE:
        if k >= matrix.shape[0]:
            rows.append(
                {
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
            metrics = score_labels(matrix, labels)
            sizes = cluster_sizes(labels, k)
            rows.append(
                {
                    "k": int(k),
                    "status": "ok",
                    "inertia": float(model.inertia_),
                    "silhouette": metrics["silhouette"],
                    "davies_bouldin": metrics["davies_bouldin"],
                    "calinski_harabasz": metrics["calinski_harabasz"],
                    "cluster_sizes": sizes,
                    "min_cluster_size": int(min(sizes)),
                    "max_cluster_size": int(max(sizes)),
                    "n_iter": int(model.n_iter_),
                }
            )
        except Exception as exc:
            rows.append(
                {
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


def print_k_selection(rows: list[dict[str, Any]]) -> None:
    print_header("3. K SELECTION COMPARISON (K-Means, K=2..10)")
    print(
        "Configuration: random_state=42, n_init=20, evaluated on the checked-in "
        "27-PC feature dataset.\n"
    )

    table_rows = []
    for row in rows:
        table_rows.append(
            [
                row["k"],
                _fmt(row.get("inertia"), 2),
                _fmt(row.get("silhouette")),
                _fmt(row.get("davies_bouldin")),
                _fmt(row.get("calinski_harabasz"), 2),
                "/".join(str(value) for value in row["cluster_sizes"])
                if row.get("cluster_sizes")
                else "n/a",
            ]
        )

    print_table(
        [
            "K",
            "Inertia (WCSS)",
            "Silhouette",
            "Davies-Bouldin",
            "Calinski-Harabasz",
            "Cluster sizes",
        ],
        table_rows,
        aligns=["right", "right", "right", "right", "right", "left"],
    )

    best_inertia = best_row(rows, "inertia", maximize=False)
    best_silhouette = best_row(rows, "silhouette", maximize=True)
    best_davies = best_row(rows, "davies_bouldin", maximize=False)
    best_calinski = best_row(rows, "calinski_harabasz", maximize=True)

    print("\nBest K according to each metric:")
    print(
        "  Inertia (lower better)            : "
        f"K={best_inertia['k'] if best_inertia else 'n/a'}"
    )
    print(
        "  Silhouette (higher better)        : "
        f"K={best_silhouette['k'] if best_silhouette else 'n/a'}"
    )
    print(
        "  Davies-Bouldin (lower better)     : "
        f"K={best_davies['k'] if best_davies else 'n/a'}"
    )
    print(
        "  Calinski-Harabasz (higher better) : "
        f"K={best_calinski['k'] if best_calinski else 'n/a'}"
    )
    print(
        "\nNote: inertia decreases monotonically as K grows, so the lowest "
        "inertia is always the largest K tested. It is not a standalone "
        "model-selection criterion."
    )

    k5_sil_rank, n_sil = rank_of(rows, 5, "silhouette", higher_is_better=True)
    k5_db_rank, n_db = rank_of(rows, 5, "davies_bouldin", higher_is_better=False)
    k5_ch_rank, n_ch = rank_of(rows, 5, "calinski_harabasz", higher_is_better=True)
    print("\nPosition of the deployed K=5 solution:")
    print(f"  Silhouette rank       : {k5_sil_rank} of {n_sil}")
    print(f"  Davies-Bouldin rank   : {k5_db_rank} of {n_db}")
    print(f"  Calinski-Harabasz rank: {k5_ch_rank} of {n_ch}")
    print(
        "  No single K wins every metric. The experiment reports the metric "
        "preferences separately instead of auto-selecting a K from one score."
    )


# ---------------------------------------------------------------------------
# Algorithm comparison
# ---------------------------------------------------------------------------
def _run_kmeans(matrix: np.ndarray, k: int) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        labels = model.fit_predict(matrix)
    return (
        labels,
        {
            "inertia": float(model.inertia_),
            "n_iter": int(model.n_iter_),
        },
        [str(warning.message) for warning in caught],
    )


def _run_agglomerative(
    matrix: np.ndarray, k: int
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        labels = model.fit_predict(matrix)
    return labels, {"linkage": "ward"}, [str(warning.message) for warning in caught]


def _run_gmm(
    matrix: np.ndarray, k: int
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    model = GaussianMixture(
        n_components=k,
        covariance_type=GMM_COVARIANCE_TYPE,
        random_state=RANDOM_STATE,
        n_init=GMM_N_INIT,
        reg_covar=GMM_REG_COVAR,
        max_iter=GMM_MAX_ITER,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(matrix)
        labels = model.predict(matrix)
    return (
        labels,
        {
            "covariance_type": GMM_COVARIANCE_TYPE,
            "n_init": GMM_N_INIT,
            "reg_covar": GMM_REG_COVAR,
            "max_iter": GMM_MAX_ITER,
            "converged": bool(model.converged_),
            "n_iter": int(model.n_iter_),
            "bic": float(model.bic(matrix)),
            "aic": float(model.aic(matrix)),
            "assignment": "argmax of predict_proba (GaussianMixture.predict)",
        },
        [str(warning.message) for warning in caught],
    )


def evaluate_algorithms(matrix: np.ndarray) -> list[dict[str, Any]]:
    algorithms: list[
        tuple[str, Callable[[np.ndarray, int], tuple[np.ndarray, dict[str, Any], list[str]]]]
    ] = [
        ("KMeans", _run_kmeans),
        ("Agglomerative-Ward", _run_agglomerative),
        ("GaussianMixture", _run_gmm),
    ]

    rows: list[dict[str, Any]] = []
    for algorithm, runner in algorithms:
        for k in K_RANGE:
            if k >= matrix.shape[0]:
                rows.append(
                    {
                        "algorithm": algorithm,
                        "k": int(k),
                        "status": "skipped: k >= number of rows",
                        "silhouette": None,
                        "davies_bouldin": None,
                        "calinski_harabasz": None,
                        "cluster_sizes": None,
                    }
                )
                continue

            try:
                labels, extra, model_warnings = runner(matrix, k)
                metrics = score_labels(matrix, labels)
                sizes = cluster_sizes(labels, k)
                found = int(np.count_nonzero(sizes))
                problems = []
                if found < k:
                    problems.append(f"{k - found} empty cluster(s)")
                if min(sizes) < 2:
                    problems.append("singleton cluster(s)")
                if extra.get("converged") is False:
                    problems.append("GMM not converged")
                status = "ok" if not problems else "warning: " + ", ".join(problems)

                row = {
                    "algorithm": algorithm,
                    "k": int(k),
                    "status": status,
                    "silhouette": metrics["silhouette"],
                    "davies_bouldin": metrics["davies_bouldin"],
                    "calinski_harabasz": metrics["calinski_harabasz"],
                    "clusters_found": found,
                    "cluster_sizes": sizes,
                    "min_cluster_size": int(min(sizes)),
                    "max_cluster_size": int(max(sizes)),
                    "warnings": model_warnings,
                }
                row.update(extra)
                rows.append(row)
            except Exception as exc:
                rows.append(
                    {
                        "algorithm": algorithm,
                        "k": int(k),
                        "status": f"failed: {type(exc).__name__}: {exc}",
                        "silhouette": None,
                        "davies_bouldin": None,
                        "calinski_harabasz": None,
                        "cluster_sizes": None,
                    }
                )
    return rows


def print_algorithm_comparison(rows: list[dict[str, Any]]) -> None:
    print_header("4. ALGORITHM COMPARISON (same 27-PC dataset)")
    print(
        "KMeans: random_state=42, n_init=20.\n"
        "Agglomerative: Ward linkage, Euclidean distance.\n"
        f"GMM: full covariance, n_init={GMM_N_INIT}, reg_covar={GMM_REG_COVAR}, "
        "assignment = argmax responsibilities.\n"
    )

    table_rows = []
    for row in rows:
        sizes = row.get("cluster_sizes")
        table_rows.append(
            [
                row["algorithm"],
                row["k"],
                _fmt(row.get("silhouette")),
                _fmt(row.get("davies_bouldin")),
                _fmt(row.get("calinski_harabasz"), 2),
                _fmt(row.get("clusters_found")),
                "/".join(str(value) for value in sizes) if sizes else "n/a",
                row.get("status", "n/a"),
            ]
        )

    print_table(
        [
            "Algorithm",
            "K",
            "Silhouette",
            "Davies-Bouldin",
            "Calinski-Harabasz",
            "Found",
            "Cluster sizes",
            "Status",
        ],
        table_rows,
        aligns=[
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "left",
            "left",
        ],
    )

    print("\nBest configuration per algorithm (highest silhouette):")
    for algorithm in ("KMeans", "Agglomerative-Ward", "GaussianMixture"):
        algorithm_rows = [row for row in rows if row["algorithm"] == algorithm]
        best = best_row(algorithm_rows, "silhouette", maximize=True)
        clean = best_row(algorithm_rows, "silhouette", maximize=True, require_clean=True)
        if best is None:
            print(f"  {algorithm:<22}: no successful configuration")
            continue
        clean_text = (
            f"K={clean['k']} (silhouette={_fmt(clean['silhouette'])})"
            if clean is not None
            else "none without warnings"
        )
        print(
            f"  {algorithm:<22}: K={best['k']} "
            f"(silhouette={_fmt(best['silhouette'])}, status={best['status']}); "
            f"best clean: {clean_text}"
        )

    overall = best_row(rows, "silhouette", maximize=True)
    if overall is not None:
        print(
            f"\nBest overall silhouette across all tested configurations: "
            f"{overall['algorithm']} K={overall['k']} "
            f"({_fmt(overall['silhouette'])})."
        )


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------
def canonical_partition(labels: np.ndarray) -> tuple[int, ...]:
    """Canonicalize arbitrary label IDs so identical partitions compare equal."""
    mapping: dict[int, int] = {}
    canonical = []
    for label in labels.tolist():
        if label not in mapping:
            mapping[label] = len(mapping)
        canonical.append(mapping[label])
    return tuple(canonical)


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
            sizes = cluster_sizes(labels, STABILITY_K)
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
        except Exception as exc:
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

    partitions = {canonical_partition(run["labels"]) for run in successful}
    identical_runs = sum(
        1 for value in ari_values if value >= 1.0 - 1e-12
    )

    silhouette_stats = _mean_std(
        [run["silhouette"] for run in successful if run["silhouette"] is not None]
    )
    inertia_stats = _mean_std(
        [run["inertia"] for run in successful if run["inertia"] is not None]
    )
    ari_stats = _mean_std(ari_values)
    pairwise_stats = _mean_std(pairwise_aris)

    # Labels are only needed for the ARI calculations above. Dropping them
    # keeps the returned structure JSON-serializable.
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
            "silhouette_mean": silhouette_stats["mean"],
            "silhouette_std": silhouette_stats["std"],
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
            "inertia_mean": inertia_stats["mean"],
            "inertia_std": inertia_stats["std"],
            "inertia_min": (
                float(min(run["inertia"] for run in successful)) if successful else None
            ),
            "inertia_max": (
                float(max(run["inertia"] for run in successful)) if successful else None
            ),
            "ari_vs_reference_mean": ari_stats["mean"],
            "ari_vs_reference_std": ari_stats["std"],
            "ari_vs_reference_min": float(min(ari_values)) if ari_values else None,
            "ari_vs_reference_max": float(max(ari_values)) if ari_values else None,
            "pairwise_ari_mean": pairwise_stats["mean"],
            "pairwise_ari_min": (
                float(min(pairwise_aris)) if pairwise_aris else None
            ),
            "pairwise_ari_max": (
                float(max(pairwise_aris)) if pairwise_aris else None
            ),
            "identical_partition_runs": int(identical_runs),
            "unique_partitions": int(len(partitions)),
            "note": (
                "Std values are population standard deviations (ddof=0) over "
                "the tested seeds. ARI compares each run to the seed-42 "
                "reference; pairwise ARI compares all pairs of successful runs."
            ),
        },
    }


def print_stability(stability: dict[str, Any]) -> None:
    print_header("5. STABILITY ANALYSIS (K-Means, K=5)")
    summary = stability["summary"]
    print(
        f"Seeds tested: {summary['n_runs']} (reference seed = "
        f"{stability['reference_seed']}); n_init={N_INIT}.\n"
    )

    table_rows = []
    for run in stability["runs"]:
        sizes = run.get("cluster_sizes")
        table_rows.append(
            [
                run["seed"],
                _fmt(run.get("inertia"), 2),
                _fmt(run.get("silhouette")),
                _fmt(run.get("ari_vs_reference")),
                "/".join(str(value) for value in sizes) if sizes else "n/a",
                run["status"],
            ]
        )

    print_table(
        [
            "Seed",
            "Inertia",
            "Silhouette",
            "ARI vs ref",
            "Cluster sizes",
            "Status",
        ],
        table_rows,
        aligns=["right", "right", "right", "right", "left", "left"],
    )

    print("\nStability summary:")
    print(
        f"  Mean silhouette          : {_fmt(summary['silhouette_mean'])} "
        f"+/- {_fmt(summary['silhouette_std'])} "
        f"(min {_fmt(summary['silhouette_min'])}, "
        f"max {_fmt(summary['silhouette_max'])})"
    )
    print(
        f"  Mean inertia             : {_fmt(summary['inertia_mean'], 2)} "
        f"+/- {_fmt(summary['inertia_std'], 2)} "
        f"(min {_fmt(summary['inertia_min'], 2)}, "
        f"max {_fmt(summary['inertia_max'], 2)})"
    )
    print(
        f"  ARI vs seed-42 reference : "
        f"{_fmt(summary['ari_vs_reference_mean'])} "
        f"+/- {_fmt(summary['ari_vs_reference_std'])} "
        f"(min {_fmt(summary['ari_vs_reference_min'])}, "
        f"max {_fmt(summary['ari_vs_reference_max'])})"
    )
    print(
        f"  Pairwise ARI             : "
        f"{_fmt(summary['pairwise_ari_mean'])} "
        f"(min {_fmt(summary['pairwise_ari_min'])}, "
        f"max {_fmt(summary['pairwise_ari_max'])})"
    )
    print(
        f"  Identical partitions     : "
        f"{summary['identical_partition_runs']}/{summary['n_runs']} runs "
        f"exactly reproduce the reference partition"
    )
    print(f"  Unique partitions        : {summary['unique_partitions']}")

    print(
        "\nLimitations of this stability test:\n"
        "  - It varies only K-Means initialization, not the data, features, PCA, "
        "or K.\n"
        "  - All runs use the same 250 repositories, so it does not measure "
        "sampling or temporal stability.\n"
        "  - High ARI means the optimizer is consistent; it does not prove the "
        "clusters are meaningful or well separated.\n"
        "  - Bootstrap or repeated held-out sampling would be needed to test "
        "data stability; that is not the same as seed stability."
    )


# ---------------------------------------------------------------------------
# Final summary and result persistence
# ---------------------------------------------------------------------------
def build_final_summary(
    dataset: dict[str, Any],
    features: dict[str, Any],
    existing: dict[str, Any],
    k_rows: list[dict[str, Any]],
    algorithm_rows: list[dict[str, Any]],
    stability: dict[str, Any],
) -> dict[str, Any]:
    best_silhouette = best_row(k_rows, "silhouette", maximize=True)
    best_davies = best_row(k_rows, "davies_bouldin", maximize=False)
    best_calinski = best_row(k_rows, "calinski_harabasz", maximize=True)
    best_inertia = best_row(k_rows, "inertia", maximize=False)
    k5_row = next((row for row in k_rows if int(row.get("k", -1)) == 5), None)

    metric_preferences = {
        "inertia": best_inertia["k"] if best_inertia else None,
        "silhouette": best_silhouette["k"] if best_silhouette else None,
        "davies_bouldin": best_davies["k"] if best_davies else None,
        "calinski_harabasz": best_calinski["k"] if best_calinski else None,
    }
    non_trivial_metrics = ("silhouette", "davies_bouldin", "calinski_harabasz")
    k5_wins = [
        name for name in non_trivial_metrics if metric_preferences.get(name) == 5
    ]

    overall_algorithm = best_row(algorithm_rows, "silhouette", maximize=True)
    clean_algorithm = best_row(
        algorithm_rows, "silhouette", maximize=True, require_clean=True
    )

    k5_sil_rank, n_sil = rank_of(k_rows, 5, "silhouette", higher_is_better=True)
    k5_db_rank, n_db = rank_of(k_rows, 5, "davies_bouldin", higher_is_better=False)
    k5_ch_rank, n_ch = rank_of(k_rows, 5, "calinski_harabasz", higher_is_better=True)

    if k5_wins:
        verdict = (
            "K=5 is best on "
            + ", ".join(k5_wins)
            + " but not on all non-trivial metrics. It needs an explicit "
            "business justification, not an 'optimal K' claim."
        )
    else:
        verdict = (
            "K=5 is not the best K on any of the three non-trivial metrics "
            "(silhouette, Davies-Bouldin, Calinski-Harabasz). The forced K=5 "
            "choice is not supported by the experimental evidence."
        )

    if k5_row is not None and k5_row.get("silhouette") is not None:
        if k5_row["silhouette"] < 0.25:
            strength = (
                "The K=5 silhouette is weak by the common rule of thumb "
                "(< 0.25 generally indicates weak structure)."
            )
        elif k5_row["silhouette"] < 0.50:
            strength = (
                "The K=5 silhouette is moderate by the common rule of thumb."
            )
        else:
            strength = "The K=5 silhouette is strong by the common rule of thumb."
    else:
        strength = "K=5 silhouette could not be computed."

    return {
        "dataset": {
            "repositories": dataset["repositories"],
            "pca_features_used_by_clustering": dataset[
                "pca_features_used_by_clustering"
            ],
            "pre_pca_features": features.get("pre_pca_feature_count"),
        },
        "pca": features.get("pca", {}),
        "existing_model_metrics": existing,
        "best_k_by_metric": metric_preferences,
        "k5_ranks": {
            "silhouette": f"{k5_sil_rank} of {n_sil}",
            "davies_bouldin": f"{k5_db_rank} of {n_db}",
            "calinski_harabasz": f"{k5_ch_rank} of {n_ch}",
        },
        "k5_wins_non_trivial_metrics": k5_wins,
        "best_algorithm_by_silhouette": (
            {
                "algorithm": overall_algorithm["algorithm"],
                "k": overall_algorithm["k"],
                "silhouette": overall_algorithm["silhouette"],
                "status": overall_algorithm["status"],
            }
            if overall_algorithm is not None
            else None
        ),
        "best_clean_algorithm_by_silhouette": (
            {
                "algorithm": clean_algorithm["algorithm"],
                "k": clean_algorithm["k"],
                "silhouette": clean_algorithm["silhouette"],
            }
            if clean_algorithm is not None
            else None
        ),
        "stability": stability["summary"],
        "verdict": verdict,
        "silhouette_interpretation": strength,
    }


def print_final_summary(
    summary: dict[str, Any],
    k_rows: list[dict[str, Any]],
    existing: dict[str, Any],
) -> None:
    print_header("6. FINAL EVALUATION SUMMARY")

    dataset = summary["dataset"]
    pca = summary["pca"]
    print(
        f"Dataset: {dataset['repositories']} repositories, "
        f"{dataset['pca_features_used_by_clustering']} PCA features, "
        f"{dataset.get('pre_pca_features')} pre-PCA features."
    )
    print(
        f"PCA: {pca.get('n_components')} components, "
        f"cumulative explained variance {_fmt(pca.get('cumulative_explained_variance'))}."
    )

    existing_sil = existing.get("silhouette")
    existing_db = existing.get("davies_bouldin")
    existing_ch = existing.get("calinski_harabasz")
    print(
        "\nDeployed K=5 model (evaluated on the same 27-PC training data):"
        f"\n  Silhouette       : {_fmt(existing_sil)}"
        f"\n  Davies-Bouldin   : {_fmt(existing_db)}"
        f"\n  Calinski-Harabasz: {_fmt(existing_ch, 2)}"
    )

    k5_row = next((row for row in k_rows if int(row.get("k", -1)) == 5), None)
    if k5_row is not None:
        print(
            "  Cluster sizes    : "
            + "/".join(str(value) for value in k5_row["cluster_sizes"])
        )

    best = summary["best_k_by_metric"]
    print(
        "\nBest K by metric:"
        f"\n  Inertia (trivial)      : K={best['inertia']}"
        f"\n  Silhouette             : K={best['silhouette']}"
        f"\n  Davies-Bouldin         : K={best['davies_bouldin']}"
        f"\n  Calinski-Harabasz      : K={best['calinski_harabasz']}"
    )
    print(
        "\nK=5 ranks:"
        f"\n  Silhouette       : {summary['k5_ranks']['silhouette']}"
        f"\n  Davies-Bouldin   : {summary['k5_ranks']['davies_bouldin']}"
        f"\n  Calinski-Harabasz: {summary['k5_ranks']['calinski_harabasz']}"
    )

    best_algorithm = summary.get("best_algorithm_by_silhouette")
    if best_algorithm:
        print(
            "\nBest algorithm/configuration by silhouette: "
            f"{best_algorithm['algorithm']} K={best_algorithm['k']} "
            f"({_fmt(best_algorithm['silhouette'])})."
        )

    stability = summary["stability"]
    print(
        "\nK=5 seed stability:"
        f"\n  Mean silhouette : {_fmt(stability['silhouette_mean'])} "
        f"+/- {_fmt(stability['silhouette_std'])}"
        f"\n  Mean inertia    : {_fmt(stability['inertia_mean'], 2)} "
        f"+/- {_fmt(stability['inertia_std'], 2)}"
        f"\n  Mean ARI vs ref : {_fmt(stability['ari_vs_reference_mean'])} "
        f"+/- {_fmt(stability['ari_vs_reference_std'])}"
        f"\n  Identical runs  : {stability['identical_partition_runs']}/"
        f"{stability['n_runs']}"
    )

    print(f"\nInterpretation: {summary['silhouette_interpretation']}")
    print(f"Verdict: {summary['verdict']}")

    if (
        best_algorithm
        and best_algorithm["k"] == 2
        and k5_row is not None
        and k5_row.get("cluster_sizes")
    ):
        sizes = k5_row["cluster_sizes"]
        print(
            "\nTrade-off: the strongest K=2 solution separates a small "
            f"high-activity group from the rest, while K=5 produces sizes "
            f"{'/'.join(str(value) for value in sizes)}. K=5 is more granular "
            "but has weaker separation; its smallest segment is correspondingly "
            "fragile."
        )

    print(
        "\nEvidence-quality notes: the checked-in features contain GitHub API "
        "page caps (contributors/releases/branches at 30), stars and watchers "
        "are identical, and date-derived features depend on when the pipeline "
        "was run. See the separate audit report for details."
    )
    print(
        "\nNo production artifacts, API code, frontend code, or training code "
        "were modified by this evaluation."
    )


def save_results(
    payload: dict[str, Any],
    k_rows: list[dict[str, Any]],
    algorithm_rows: list[dict[str, Any]],
    stability: dict[str, Any],
) -> list[Path]:
    written: list[Path] = []
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        k_frame = pd.DataFrame(k_rows)
        k_path = RESULTS_DIR / "k_selection.csv"
        k_frame.to_csv(k_path, index=False)
        written.append(k_path)

        algorithm_frame = pd.DataFrame(algorithm_rows)
        algorithm_path = RESULTS_DIR / "algorithm_comparison.csv"
        algorithm_frame.to_csv(algorithm_path, index=False)
        written.append(algorithm_path)

        stability_rows = []
        for run in stability["runs"]:
            stability_rows.append(
                {
                    "seed": run["seed"],
                    "status": run["status"],
                    "inertia": run["inertia"],
                    "silhouette": run["silhouette"],
                    "ari_vs_reference": run.get("ari_vs_reference"),
                    "cluster_sizes": (
                        "/".join(str(value) for value in run["cluster_sizes"])
                        if run.get("cluster_sizes")
                        else None
                    ),
                }
            )
        stability_path = RESULTS_DIR / "stability_analysis.csv"
        pd.DataFrame(stability_rows).to_csv(stability_path, index=False)
        written.append(stability_path)

        json_path = RESULTS_DIR / "evaluation_results.json"
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        written.append(json_path)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        timestamped_path = RESULTS_DIR / f"evaluation_results_{timestamp}.json"
        with open(timestamped_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        written.append(timestamped_path)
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
# Existing deployed model evaluation
# ---------------------------------------------------------------------------
def evaluate_existing_model(
    matrix: np.ndarray,
    labels: np.ndarray | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": labels is not None,
        "k": int(len(np.unique(labels))) if labels is not None else None,
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
        "cluster_sizes": None,
    }
    if labels is None:
        return result

    try:
        metrics = score_labels(matrix, labels)
        result.update(metrics)
        sizes = cluster_sizes(labels, int(labels.max()) + 1)
        result["cluster_sizes"] = sizes
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    print_header("OSRA ML EVALUATION BENCHMARK")
    print(
        "Read-only evaluation. Production artifacts and the prediction "
        "pipeline are not modified.\n"
    )
    print(f"Python  : {sys.version.split()[0]}")
    print(f"pandas  : {pd.__version__}")
    print(f"numpy   : {np.__version__}")
    print(f"sklearn : {sklearn.__version__}")

    try:
        feature_frame, matrix = load_feature_matrix()
    except EvaluationError as exc:
        print(f"\nERROR: {exc}")
        return 1

    labels, label_note = load_cluster_labels(matrix.shape[0])
    dataset_info = collect_dataset_info(feature_frame, labels)
    features_info = collect_features_and_artifacts(matrix, labels)
    existing = evaluate_existing_model(matrix, labels)

    print_header("1. DATASET INFORMATION")
    print(f"Training feature dataset : {dataset_info['training_feature_dataset']}")
    print(
        f"Repositories             : {dataset_info['repositories']}"
    )
    print(
        "PCA features used        : "
        f"{dataset_info['pca_features_used_by_clustering']}"
    )
    processed = dataset_info["processed_dataset"]
    if processed.get("available"):
        print(
            f"Processed metadata table : {processed['rows']} rows x "
            f"{processed['columns']} columns ({processed['path']})"
        )
        print(f"Missing values           : {processed['missing_values']}")
        print(
            "Duplicate owner/repo     : "
            f"{processed['duplicate_owner_repository']}"
        )
        if processed.get("category_counts"):
            categories = ", ".join(
                f"{key}={value}"
                for key, value in processed["category_counts"].items()
            )
            print(f"Source categories        : {categories}")
        if processed.get("language_counts"):
            languages = ", ".join(
                f"{key}={value}"
                for key, value in list(processed["language_counts"].items())[:8]
            )
            print(f"Language counts (top 8)  : {languages}")
        if processed.get("created_at_range"):
            print(
                "Created-at range         : "
                f"{processed['created_at_range']['min']} to "
                f"{processed['created_at_range']['max']}"
            )
        if processed.get("updated_at_max"):
            print(f"Latest updated_at        : {processed['updated_at_max']}")
        if processed.get("github_page_caps"):
            caps = ", ".join(
                f"{key}: max={value['max_observed']}, "
                f"at_cap={value['count_at_max_30']}"
                for key, value in processed["github_page_caps"].items()
            )
            print(f"GitHub API page caps     : {caps}")
        if processed.get("stars_equal_watchers") is not None:
            print(
                "Stars == watchers        : "
                f"{processed['stars_equal_watchers']}/{processed['rows']} rows"
            )
        if processed.get("archived_repositories") is not None:
            print(
                f"Archived repositories    : "
                f"{processed['archived_repositories']}"
            )
    else:
        print(
            "Processed metadata table : unavailable"
            + (
                f" ({processed.get('note')})"
                if processed.get("note")
                else ""
            )
        )

    if label_note:
        print(f"Deployed labels          : {label_note}")
    else:
        print("Deployed labels          : loaded from clustered_dataset.csv")

    print_header("2. FEATURE AND PCA INFORMATION")
    print(
        "Pre-PCA feature count    : "
        f"{features_info.get('pre_pca_feature_count')}"
    )
    pre_columns = features_info.get("pre_pca_feature_columns") or []
    if pre_columns:
        print(f"Pre-PCA feature columns  : {', '.join(pre_columns)}")
    print(
        "PCA components           : "
        f"{features_info.get('pca', {}).get('n_components')}"
    )
    print(
        "Cumulative variance      : "
        f"{_fmt(features_info.get('pca', {}).get('cumulative_explained_variance'))}"
    )
    first_5 = features_info.get("pca", {}).get("first_5_cumulative") or []
    if first_5:
        print(
            "First 5 cumulative EVR   : "
            + ", ".join(_fmt(value) for value in first_5)
        )
    encoder_categories = features_info.get("encoder", {}).get("categories")
    if encoder_categories:
        print(
            "Language categories      : "
            + ", ".join(encoder_categories[0])
        )

    print("\nArtifact audit:")
    print(
        "  scaler.pkl             : "
        f"{features_info.get('scaler', {}).get('type', 'unavailable')}, "
        f"input features={features_info.get('scaler', {}).get('n_features_in')}"
    )
    print(
        "  pca.pkl                : "
        f"{features_info.get('pca', {}).get('type', 'unavailable')}, "
        f"input={features_info.get('pca', {}).get('n_features_in')}, "
        f"components={features_info.get('pca', {}).get('n_components')}"
    )
    km_info = features_info.get("kmeans", {})
    print(
        "  kmeans.pkl             : "
        f"{km_info.get('type', 'unavailable')}, "
        f"K={km_info.get('n_clusters')}, "
        f"input features={km_info.get('n_features_in')}, "
        f"inertia={_fmt(km_info.get('inertia'), 2)}, "
        f"random_state={km_info.get('random_state')}, "
        f"n_init={km_info.get('n_init')}"
    )
    checks = features_info.get("consistency_checks", {})
    print(
        "  labels match stored    : "
        f"{checks.get('kmeans_labels_match_stored', 'n/a')}"
    )
    print(
        "  predict() matches      : "
        f"{checks.get('kmeans_predict_matches_stored', 'n/a')}"
    )
    print(
        "  PCA components match   : "
        f"{checks.get('pca_components_match_dataset', 'n/a')}"
    )
    print(
        "  PCA input matches cols : "
        f"{checks.get('pca_input_matches_feature_columns', 'n/a')}"
    )
    print(
        "  scaler input match     : "
        f"{checks.get('scaler_input_matches_feature_columns', 'n/a')}"
    )
    artifact_warnings = features_info.get("artifact_warnings", {})
    if any(artifact_warnings.values()):
        print("  Artifact load notes:")
        for artifact, notes in artifact_warnings.items():
            if notes:
                print(f"    {artifact}: {'; '.join(notes)}")

    print(
        "\nEvaluation space: all metrics below are computed on the exact "
        "checked-in 27-PC matrix used to fit the deployed K-Means model. "
        "This is an in-sample evaluation; it is not an out-of-sample "
        "generalization estimate."
    )

    k_rows = evaluate_k_selection(matrix)
    print_k_selection(k_rows)

    algorithm_rows = evaluate_algorithms(matrix)
    print_algorithm_comparison(algorithm_rows)

    stability = evaluate_stability(matrix)
    print_stability(stability)

    final_summary = build_final_summary(
        dataset_info,
        features_info,
        existing,
        k_rows,
        algorithm_rows,
        stability,
    )
    print_final_summary(final_summary, k_rows, existing)

    best_by_algorithm: dict[str, Any] = {}
    for algorithm in ("KMeans", "Agglomerative-Ward", "GaussianMixture"):
        rows_for_algorithm = [
            row for row in algorithm_rows if row["algorithm"] == algorithm
        ]
        best = best_row(rows_for_algorithm, "silhouette", maximize=True)
        best_by_algorithm[algorithm] = (
            {"k": best["k"], "silhouette": best["silhouette"]}
            if best is not None
            else None
        )

    payload = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": _rel(Path(__file__).resolve()),
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "mode": "read-only evaluation",
        },
        "configuration": {
            "k_range": list(K_RANGE),
            "random_state": RANDOM_STATE,
            "n_init": N_INIT,
            "stability_k": STABILITY_K,
            "stability_seeds": [int(seed) for seed in STABILITY_SEEDS],
            "gmm_covariance_type": GMM_COVARIANCE_TYPE,
            "gmm_n_init": GMM_N_INIT,
            "gmm_reg_covar": GMM_REG_COVAR,
            "gmm_max_iter": GMM_MAX_ITER,
            "evaluation_space": "checked-in 27-component PCA feature dataset",
        },
        "dataset": dataset_info,
        "features_and_pca": features_info,
        "existing_model": existing,
        "k_selection": {
            "table": k_rows,
            "best_by_metric": final_summary["best_k_by_metric"],
            "k5_ranks": final_summary["k5_ranks"],
        },
        "algorithm_comparison": {
            "table": algorithm_rows,
            "best_by_algorithm": best_by_algorithm,
            "best_overall_by_silhouette": final_summary[
                "best_algorithm_by_silhouette"
            ],
            "best_clean_by_silhouette": final_summary[
                "best_clean_algorithm_by_silhouette"
            ],
        },
        "stability": stability,
        "final_summary": final_summary,
        "limitations": [
            "In-sample evaluation: PCA and K-Means were fitted on all 250 rows "
            "and metrics are reported on those same rows.",
            "No train/test split or external validation dataset exists.",
            "Seed stability varies initialization only; it is not data or "
            "temporal stability.",
            "Contributors, releases, and branches are capped at 30 by GitHub "
            "API pagination defaults.",
            "Date-derived features depend on pd.Timestamp.now() at pipeline "
            "run time; exact artifact reproduction requires the original "
            "snapshot date.",
        ],
    }

    save_results(payload, k_rows, algorithm_rows, stability)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
