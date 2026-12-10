"""Read-only cluster profiling for the fresh OSRA dataset (V5 vs V6).

This script does not modify the source datasets, the V0-V7 definitions, or the
production model.  It reuses the variant construction and PCA/KMeans
methodology from :mod:`ml.scripts.feature_experiments` (imported read-only) and
profiles the resulting clusters using the *original* repository features so the
segments can be interpreted without PCA coordinates.

Outputs are written only to ``server/ml/cluster_profiling_fresh/`` unless
``--output-dir`` is supplied.

Run from ``server``:

    python -m ml.scripts.cluster_profiling_fresh
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

import ml.scripts.feature_experiments as fe
from ml.utils.feature_transformer import (
    COLLECTION_METADATA_COLUMNS,
    engineer_features,
    resolve_reference_timestamp,
)

BASE_DIR = fe.BASE_DIR
DEFAULT_INPUT = BASE_DIR / "data" / "processed" / "processed_dataset_fresh.csv"
DEFAULT_EXPERIMENT_DIR = (
    BASE_DIR / "feature_experiments" / "fresh_dataset_20261208_102458"
)
DEFAULT_OUTPUT = BASE_DIR / "cluster_profiling_fresh"

RANDOM_STATE = fe.RANDOM_STATE
N_INIT = fe.N_INIT
K_RANGE = list(fe.K_RANGE)
STABILITY_SEEDS = [int(seed) for seed in fe.STABILITY_SEEDS]

PROFILE_VARIANTS = ["V5_drop_capped_log", "V6_selected"]

# Configurations profiled in detail.  K=5 is the primary comparison; K=2, 4 and
# 6 bracket it to test whether K=5 is a sensible segmentation choice.
PROFILE_CONFIGS = [
    ("V6_selected", 5),
    ("V5_drop_capped_log", 5),
    ("V6_selected", 2),
    ("V6_selected", 4),
    ("V6_selected", 6),
]

# Original / engineered features used for interpretation.  These are measured
# from the dataset, independent of the features a variant clusters on.
PROFILE_FEATURES = [
    "stars",
    "forks",
    "subscribers",
    "open_issues",
    "size",
    "topics_count",
    "contributors",
    "releases",
    "branches",
    "readme_size",
    "repository_age_days",
    "days_since_last_update",
    "days_since_last_commit",
    "stars_per_day",
    "contributors_per_day",
    "releases_per_year",
    "issues_per_star",
    "fork_star_ratio",
    "archived",
    "has_wiki",
    "has_projects",
    "has_pages",
]

# Compact set shown in the narrative and representative-repository table.
KEY_FEATURES = [
    "stars",
    "forks",
    "contributors",
    "releases",
    "branches",
    "open_issues",
    "size",
    "readme_size",
    "days_since_last_update",
    "days_since_last_commit",
    "stars_per_day",
]


def _variant(key: str) -> fe.Variant:
    return next(variant for variant in fe.VARIANTS if variant.key == key)


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        if np.isnan(value):
            return "n/a"
    except TypeError:
        pass
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.{digits}f}"
    return str(value)


def align_to_reference(
    reference: np.ndarray, labels: np.ndarray, k: int
) -> np.ndarray:
    """Relabel ``labels`` to best match ``reference`` (permutation-invariant)."""
    contingency = np.zeros((k, k), dtype=int)
    for ref_label, label in zip(reference, labels):
        contingency[int(ref_label), int(label)] += 1
    rows, cols = linear_sum_assignment(-contingency)
    mapping = {int(col): int(row) for row, col in zip(rows, cols)}
    fallback = next((int(c) for c in range(k) if int(c) not in mapping), 0)
    return np.array([mapping.get(int(label), fallback) for label in labels])


def stability_for_k(
    matrix: np.ndarray, k: int
) -> tuple[dict[str, Any], pd.DataFrame]:
    """30-seed initialization stability plus per-repository label flips."""
    reference_labels: np.ndarray | None = None
    aris: list[float] = []
    pairwise: list[float] = []
    partitions: set[tuple[int, ...]] = set()
    identical = 0
    successes: list[np.ndarray] = []
    flip_counts = np.zeros(matrix.shape[0], dtype=int)
    per_seed_mismatch: list[int] = []

    for seed in STABILITY_SEEDS:
        model = KMeans(n_clusters=k, random_state=seed, n_init=N_INIT)
        labels = model.fit_predict(matrix)
        partitions.add(
            tuple(pd.factorize(labels, sort=False)[0].tolist())
        )
        if seed == RANDOM_STATE:
            reference_labels = labels
        successes.append(labels)

    assert reference_labels is not None
    for labels in successes:
        ari = float(adjusted_rand_score(reference_labels, labels))
        aris.append(ari)
        if ari >= 1.0 - 1e-12:
            identical += 1
        aligned = align_to_reference(reference_labels, labels, k)
        mismatches = int((aligned != reference_labels).sum())
        per_seed_mismatch.append(mismatches)
        flip_counts += (aligned != reference_labels).astype(int)
    for index, left in enumerate(successes):
        for right in successes[index + 1 :]:
            pairwise.append(float(adjusted_rand_score(left, right)))

    per_repo = pd.DataFrame(
        {
            "reference_cluster": reference_labels,
            "flip_count": flip_counts,
            "flip_frequency": flip_counts / len(STABILITY_SEEDS),
            "per_seed_mismatch_mean": float(np.mean(per_seed_mismatch)),
        }
    )
    summary = {
        "stability_mean_ari": float(np.mean(aris)),
        "stability_std_ari": float(np.std(aris, ddof=0)),
        "stability_min_ari": float(np.min(aris)),
        "stability_max_ari": float(np.max(aris)),
        "stability_pairwise_ari_mean": float(np.mean(pairwise)),
        "stability_pairwise_ari_min": float(np.min(pairwise)),
        "stability_identical_runs": int(identical),
        "stability_unique_partitions": int(len(partitions)),
        "stability_mean_label_mismatch": float(np.mean(per_seed_mismatch)),
        "stability_max_label_mismatch": int(np.max(per_seed_mismatch)),
        "stability_mean_flip_frequency": float(
            per_repo["flip_frequency"].mean()
        ),
        "stability_repos_never_flip": int(
            (per_repo["flip_count"] == 0).sum()
        ),
    }
    return summary, per_repo


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile V5/V6 clusters on the fresh OSRA dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    input_path = args.input.resolve()
    experiment_dir = args.experiment_dir.resolve()
    output_dir = args.output_dir.resolve()

    print("=" * 96)
    print("OSRA FRESH-DATASET CLUSTER PROFILING (V5 vs V6)")
    print("Read-only analysis; no datasets, model artifacts, or production code modified.")
    print("=" * 96)
    print(f"Python  : {sys.version.split()[0]}")
    print(f"pandas  : {pd.__version__}")
    print(f"numpy   : {np.__version__}")
    print(f"sklearn : {sklearn.__version__}")
    print(f"Input   : {input_path}")
    print(f"Results : {experiment_dir}")

    processed = fe.load_processed_dataset(input_path)
    reference = resolve_reference_timestamp(processed)
    engineered = engineer_features(processed, reference_timestamp=reference)
    language_matrix = fe.build_language_matrix(engineered)
    category_values = processed["category"].astype("category")
    category_codes = category_values.cat.codes.to_numpy()

    print(f"Reference timestamp: {reference.isoformat()}")
    print(f"Repositories       : {len(processed)}")

    # --------------------------- data checks ---------------------------
    assert len(processed) == 248, len(processed)
    metadata_in_frame = [
        column for column in COLLECTION_METADATA_COLUMNS if column in engineered.columns
    ]
    numeric_baseline = engineered[fe.BASELINE_FEATURES].to_numpy(dtype=float)
    checks = {
        "repositories": int(len(processed)),
        "baseline_feature_count": int(len(fe.BASELINE_FEATURES)),
        "language_one_hot_count": int(language_matrix.shape[1]),
        "total_v0_features": int(len(fe.BASELINE_FEATURES) + language_matrix.shape[1]),
        "nan_in_baseline": int(np.isnan(numeric_baseline).sum()),
        "inf_in_baseline": int(np.isinf(numeric_baseline).sum()),
        "duplicate_owner_repository": int(
            processed.duplicated(subset=["owner", "repository"]).sum()
        ),
        "collection_metadata_in_engineered": metadata_in_frame,
    }
    print("\nData checks:")
    for key, value in checks.items():
        print(f"  {key:38s}: {value}")

    # --------------------------- variant spaces ---------------------------
    variant_state: dict[str, dict[str, Any]] = {}
    for key in PROFILE_VARIANTS:
        variant = _variant(key)
        frame, log_columns = fe.build_variant_frame(
            engineered, language_matrix, variant
        )
        assert not any(
            column in COLLECTION_METADATA_COLUMNS for column in frame.columns
        )
        values = frame.to_numpy(dtype=float)
        assert np.isfinite(values).all(), f"{key} has non-finite values"
        scaler, pca, matrix = fe.fit_pca(frame)
        variant_state[key] = {
            "frame": frame,
            "log_columns": log_columns,
            "matrix": matrix,
            "pca_components": int(pca.n_components_),
            "pca_evr": float(pca.explained_variance_ratio_.sum()),
            "labels": {},
            "metrics": {},
            "stability": {},
            "per_repo": {},
        }
        print(
            f"\n{key}: {frame.shape[1]} input features -> "
            f"{pca.n_components_} PCs, cumulative EVR {pca.explained_variance_ratio_.sum():.4f}"
        )
        print(f"  log1p columns ({len(log_columns)}): {', '.join(log_columns)}")

    # --------------------------- metrics + stability ---------------------------
    for key in PROFILE_VARIANTS:
        state = variant_state[key]
        matrix = state["matrix"]
        print(f"\nEvaluating {key} for K={K_RANGE[0]}..{K_RANGE[-1]} ...")
        for k in K_RANGE:
            model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
            labels = model.fit_predict(matrix)
            sizes = np.bincount(labels, minlength=k)
            state["labels"][k] = labels
            stability, per_repo = stability_for_k(matrix, k)
            per_repo.insert(0, "k", k)
            per_repo.insert(0, "variant", key)
            per_repo.insert(
                3, "owner", processed["owner"].to_numpy()
            )
            per_repo.insert(4, "repository", processed["repository"].to_numpy())
            per_repo.insert(5, "category", processed["category"].to_numpy())
            state["metrics"][k] = {
                "variant": key,
                "k": int(k),
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(matrix, labels)),
                "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
                "cluster_sizes": sizes.tolist(),
                "cluster_sizes_text": "/".join(str(int(size)) for size in sizes),
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
                "largest_cluster_share": float(sizes.max() / len(labels)),
                "n_singletons": int((sizes == 1).sum()),
                "n_tiny_le5": int((sizes <= 5).sum()),
                "n_tiny_le10": int((sizes <= 10).sum()),
                "ari_vs_category": float(
                    adjusted_rand_score(category_codes, labels)
                ),
                "nmi_vs_category": float(
                    normalized_mutual_info_score(category_codes, labels)
                ),
                "category_silhouette": float(
                    silhouette_score(matrix, category_codes)
                ),
                **stability,
            }
            state["stability"][k] = stability
            state["per_repo"][k] = per_repo
            print(
                f"  K={k:2d} sil={state['metrics'][k]['silhouette']:.4f} "
                f"DB={state['metrics'][k]['davies_bouldin']:.4f} "
                f"CH={state['metrics'][k]['calinski_harabasz']:.2f} "
                f"sizes={state['metrics'][k]['cluster_sizes_text']} "
                f"stabARI={stability['stability_mean_ari']:.4f}"
            )

    # --------------------------- cross-check saved results ---------------------------
    verification: dict[str, Any] = {"checked": False}
    saved_k = experiment_dir / "k_selection_by_variant.csv"
    saved_stability = experiment_dir / "stability_by_variant.csv"
    if saved_k.exists():
        saved = pd.read_csv(saved_k)
        mismatches = []
        for key in PROFILE_VARIANTS:
            for k in K_RANGE:
                row = saved[(saved["variant"] == key) & (saved["k"] == k)]
                if row.empty:
                    mismatches.append(f"{key} K={k}: missing")
                    continue
                row = row.iloc[0]
                metric = variant_state[key]["metrics"][k]
                if abs(float(row["silhouette"]) - metric["silhouette"]) > 1e-9:
                    mismatches.append(f"{key} K={k}: silhouette")
                if (
                    abs(float(row["davies_bouldin"]) - metric["davies_bouldin"])
                    > 1e-9
                ):
                    mismatches.append(f"{key} K={k}: davies_bouldin")
                if (
                    abs(
                        float(row["calinski_harabasz"])
                        - metric["calinski_harabasz"]
                    )
                    > 1e-6
                ):
                    mismatches.append(f"{key} K={k}: calinski_harabasz")
                if row["cluster_sizes_text"] != metric["cluster_sizes_text"]:
                    mismatches.append(f"{key} K={k}: cluster_sizes")
        verification = {
            "checked": True,
            "k_metrics_match_saved": not mismatches,
            "mismatches": mismatches,
        }
        print(
            "\nCross-check vs saved k_selection_by_variant.csv: "
            + ("EXACT MATCH" if not mismatches else f"{len(mismatches)} mismatches")
        )

    if saved_stability.exists():
        saved = pd.read_csv(saved_stability)
        stability_ok = True
        for key in PROFILE_VARIANTS:
            row = saved[saved["variant"] == key]
            if row.empty:
                stability_ok = False
                continue
            row = row.iloc[0]
            metric = variant_state[key]["metrics"][5]
            if (
                abs(
                    float(row["ari_vs_reference_mean"])
                    - metric["stability_mean_ari"]
                )
                > 1e-9
            ):
                stability_ok = False
            if int(row["identical_partition_runs"]) != metric[
                "stability_identical_runs"
            ]:
                stability_ok = False
        verification["k5_stability_matches_saved"] = stability_ok
        print(
            "Cross-check vs saved stability_by_variant.csv (K=5): "
            + ("EXACT MATCH" if stability_ok else "MISMATCH")
        )

    # --------------------------- profiles ---------------------------
    profile_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    representative_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []

    category_names = list(category_values.cat.categories)
    for key, k in PROFILE_CONFIGS:
        state = variant_state[key]
        labels = state["labels"][k]
        matrix = state["matrix"]
        clusters = sorted(np.unique(labels).tolist())
        star_medians = {
            cluster: float(
                engineered.loc[labels == cluster, "stars"].median()
            )
            for cluster in clusters
        }
        rank_map = {
            cluster: rank + 1
            for rank, cluster in enumerate(
                sorted(clusters, key=lambda c: star_medians[c], reverse=True)
            )
        }
        config_ari = state["metrics"][k]["ari_vs_category"]
        config_nmi = state["metrics"][k]["nmi_vs_category"]
        config_cat_sil = state["metrics"][k]["category_silhouette"]

        for cluster in clusters:
            mask = labels == cluster
            n = int(mask.sum())
            cluster_frame = engineered.loc[mask]
            overall_row: dict[str, Any] = {
                "variant": key,
                "k": int(k),
                "cluster": int(cluster),
                "rank_by_median_stars": int(rank_map[cluster]),
                "n": n,
                "share": float(n / len(labels)),
            }
            for feature in PROFILE_FEATURES:
                overall_row[f"{feature}_mean"] = float(
                    cluster_frame[feature].mean()
                )
                overall_row[f"{feature}_median"] = float(
                    cluster_frame[feature].median()
                )
            category_counts = cluster_frame["category"].value_counts()
            dominant = str(category_counts.index[0])
            overall_row["top_category"] = dominant
            overall_row["top_category_share"] = float(
                category_counts.iloc[0] / n
            )
            profile_rows.append(overall_row)

            # Long-form comparison against the whole dataset.
            for feature in PROFILE_FEATURES:
                cluster_mean = float(cluster_frame[feature].mean())
                cluster_median = float(cluster_frame[feature].median())
                overall_mean = float(engineered[feature].mean())
                overall_median = float(engineered[feature].median())
                overall_std = float(engineered[feature].std())
                log2_fold = float(
                    np.log2((cluster_median + 1) / (overall_median + 1))
                )
                standardized = (
                    (cluster_mean - overall_mean) / overall_std
                    if overall_std > 0
                    else 0.0
                )
                comparison_rows.append(
                    {
                        "variant": key,
                        "k": int(k),
                        "cluster": int(cluster),
                        "n": n,
                        "feature": feature,
                        "cluster_mean": cluster_mean,
                        "cluster_median": cluster_median,
                        "overall_mean": overall_mean,
                        "overall_median": overall_median,
                        "mean_difference": cluster_mean - overall_mean,
                        "log2_median_fold_change": log2_fold,
                        "standardized_mean_difference": float(standardized),
                        "abs_log2_median_fold_change": abs(log2_fold),
                    }
                )

            # Representative repositories: closest to the cluster centroid in
            # the variant's PCA space.
            cluster_points = matrix[mask]
            centroid = cluster_points.mean(axis=0)
            distances = np.linalg.norm(cluster_points - centroid, axis=1)
            order = np.argsort(distances)[:5]
            member_indices = np.where(mask)[0][order]
            for position, member in enumerate(member_indices, start=1):
                row = {
                    "variant": key,
                    "k": int(k),
                    "cluster": int(cluster),
                    "representative_rank": int(position),
                    "owner": processed.iloc[member]["owner"],
                    "repository": processed.iloc[member]["repository"],
                    "category": processed.iloc[member]["category"],
                    "distance_to_centroid": float(
                        np.linalg.norm(matrix[member] - centroid)
                    ),
                }
                for feature in KEY_FEATURES:
                    row[feature] = float(engineered.iloc[member][feature])
                representative_rows.append(row)

            # Category composition (descriptive diagnostic only).
            for category in category_names:
                count = int((cluster_frame["category"] == category).sum())
                category_rows.append(
                    {
                        "variant": key,
                        "k": int(k),
                        "cluster": int(cluster),
                        "category": category,
                        "count": count,
                        "cluster_size": n,
                        "share": float(count / n),
                        "dominant_category": dominant,
                        "dominant_share": float(category_counts.iloc[0] / n),
                        "ari_vs_category": config_ari,
                        "nmi_vs_category": config_nmi,
                        "category_silhouette": config_cat_sil,
                    }
                )

    # Rank distinguishing features within each cluster.
    comparison = pd.DataFrame(comparison_rows)
    comparison["rank"] = (
        comparison.groupby(["variant", "k", "cluster"])[
            "abs_log2_median_fold_change"
        ]
        .rank(ascending=False, method="first")
        .astype(int)
    )
    comparison = comparison.sort_values(
        ["variant", "k", "cluster", "rank"]
    ).reset_index(drop=True)

    # --------------------------- model selection comparison ---------------------------
    model_rows: list[dict[str, Any]] = []
    for k in K_RANGE:
        v5_labels = variant_state["V5_drop_capped_log"]["labels"][k]
        v6_labels = variant_state["V6_selected"]["labels"][k]
        ari_between = float(adjusted_rand_score(v5_labels, v6_labels))
        for key in PROFILE_VARIANTS:
            metric = dict(variant_state[key]["metrics"][k])
            metric["ari_v5_vs_v6"] = ari_between
            metric["practical_balanced"] = bool(
                metric["min_cluster_size"] >= 20
                and metric["largest_cluster_share"] <= 0.40
            )
            notes = []
            if metric["n_tiny_le10"]:
                notes.append(f"{metric['n_tiny_le10']} cluster(s) <= 10")
            if metric["largest_cluster_share"] > 0.40:
                notes.append(
                    f"largest cluster {metric['largest_cluster_share']:.0%}"
                )
            if k == 5:
                notes.append("stability reference K")
            metric["notes"] = "; ".join(notes)
            model_rows.append(metric)
    model_comparison = pd.DataFrame(model_rows)

    # --------------------------- transform audit ---------------------------
    transform_rows: list[dict[str, Any]] = []
    for key in PROFILE_VARIANTS:
        variant = _variant(key)
        state = variant_state[key]
        kept_columns = set(state["frame"].columns)
        log_columns = set(state["log_columns"])
        for feature in fe.BASELINE_FEATURES + list(language_matrix.columns):
            series = (
                engineered[feature]
                if feature in engineered.columns
                else language_matrix[feature]
            )
            if feature not in kept_columns:
                action = "dropped"
            elif feature in log_columns:
                action = "log1p + standardize"
            else:
                action = "standardize"
            transform_rows.append(
                {
                    "variant": key,
                    "feature": feature,
                    "action": action,
                    "raw_min": float(series.min()),
                    "raw_max": float(series.max()),
                    "raw_skew": (
                        None
                        if series.nunique() <= 2
                        else float(series.skew())
                    ),
                    "raw_median": float(series.median()),
                }
            )
    transform_audit = pd.DataFrame(transform_rows)

    # --------------------------- write outputs ---------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    profiles = pd.DataFrame(profile_rows)
    representatives = pd.DataFrame(representative_rows)
    category_diag = pd.DataFrame(category_rows)

    stability_changes = pd.concat(
        [
            variant_state["V5_drop_capped_log"]["per_repo"][5],
            variant_state["V6_selected"]["per_repo"][5],
        ],
        ignore_index=True,
    ).sort_values(["variant", "flip_frequency"], ascending=[True, False])

    outputs = {
        "cluster_profiles.csv": profiles,
        "cluster_feature_comparison.csv": comparison,
        "representative_repositories.csv": representatives,
        "cluster_category_diagnostics.csv": category_diag,
        "model_selection_comparison.csv": model_comparison,
        "feature_transform_audit.csv": transform_audit,
        "stability_label_changes.csv": stability_changes,
    }
    for name, frame in outputs.items():
        frame.to_csv(output_dir / name, index=False)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "input_dataset": str(input_path),
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "reference_timestamp": reference.isoformat(),
        "data_checks": checks,
        "verification": verification,
        "variants": {
            key: {
                "pca_components": state["pca_components"],
                "pca_explained_variance": state["pca_evr"],
                "n_input_features": int(state["frame"].shape[1]),
                "log1p_columns": state["log_columns"],
            }
            for key, state in variant_state.items()
        },
        "profile_configs": [
            {"variant": key, "k": int(k)} for key, k in PROFILE_CONFIGS
        ],
        "stability_seeds": STABILITY_SEEDS,
        "notes": [
            "KMeans random_state=42, n_init=20; PCA n_components=0.95.",
            "Categories are sampling strata, not ground-truth labels.",
            "Metrics are in-sample; stability varies initialization only.",
        ],
    }
    with open(output_dir / "run_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=str)

    # --------------------------- console summary ---------------------------
    print("\n" + "=" * 96)
    print("MODEL SELECTION: V5 vs V6 across K")
    print("=" * 96)
    display = model_comparison[
        [
            "variant",
            "k",
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "cluster_sizes_text",
            "min_cluster_size",
            "largest_cluster_share",
            "stability_mean_ari",
            "stability_min_ari",
            "ari_v5_vs_v6",
            "practical_balanced",
        ]
    ]
    print(display.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\n" + "=" * 96)
    print("K=5 CLUSTER PROFILES (medians; original features)")
    print("=" * 96)
    show_features = [
        "stars",
        "forks",
        "contributors",
        "releases",
        "branches",
        "open_issues",
        "size",
        "readme_size",
        "days_since_last_update",
        "days_since_last_commit",
    ]
    for key in ["V6_selected", "V5_drop_capped_log"]:
        subset = profiles[(profiles["variant"] == key) & (profiles["k"] == 5)]
        print(f"\n{key} (K=5)")
        header = (
            f"{'cl':>2} {'n':>4} {'cat':<12} {'st':>8} "
            + " ".join(f"{feature[:8]:>9}" for feature in show_features)
        )
        print(header)
        for row in subset.sort_values("rank_by_median_stars").itertuples():
            values = " ".join(
                f"{getattr(row, feature + '_median'):>9.0f}"
                for feature in show_features
            )
            print(
                f"{row.cluster:>2} {row.n:>4} {row.top_category[:11]:<12} "
                f"{row.top_category_share:>8.2f} {values}"
            )

    print("\n" + "=" * 96)
    print("TOP DISTINGUISHING FEATURES PER CLUSTER")
    print("=" * 96)
    for key, k in PROFILE_CONFIGS:
        subset = comparison[
            (comparison["variant"] == key)
            & (comparison["k"] == k)
            & (comparison["rank"] <= 4)
        ]
        print(f"\n{key} K={k}")
        for cluster, group in subset.groupby("cluster"):
            features = ", ".join(
                f"{row.feature}({row.log2_median_fold_change:+.1f})"
                for row in group.sort_values("rank").itertuples()
            )
            print(f"  cluster {int(cluster):>2}: {features}")

    print("\n" + "=" * 96)
    print("VERIFICATION")
    print("=" * 96)
    print(json.dumps(verification, indent=2, default=str))
    print(f"\nOutputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
