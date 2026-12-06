# OSRA ML Pipeline Audit and Evaluation Notes

**Date:** 2026-12-06  
**Scope:** read-only audit of the checked-in OSRA clustering pipeline and the
experiments in `server/ml/scripts/evaluation_benchmark.py`.

## 1. Constraints respected

No production prediction code, API endpoint, frontend file, training script, or
model artifact was modified. The only additions are:

- `server/ml/scripts/evaluation_benchmark.py`
- `server/ml/evaluation_results/`
- this audit note

The evaluation uses the checked-in datasets and artifacts only. It does not call
the GitHub API or Gemini.

## 2. Pipeline trace

The production pipeline is:

1. `ml/scripts/collect_data.py`
   - reads `data/raw/repositories.csv`
   - calls the GitHub REST API
   - writes `data/raw/repository_dataset.csv`
2. `ml/scripts/preprocess.py`
   - drops duplicate `(owner, repository)` rows
   - fills missing language/license/readme/contributors/releases
   - converts booleans and dates
   - writes `data/processed/processed_dataset.csv`
3. `ml/scripts/feature_engineering.py`
   - maps languages outside the top 8 to `Other`
   - calls `ml/utils/feature_transformer.py::engineer_features`
   - one-hot encodes `language` only
   - drops identifiers, category, license, language, dates, default branch
   - fits `StandardScaler`
   - fits `PCA(n_components=0.95, random_state=42)`
   - writes `data/processed/feature_dataset.csv`
   - writes `scaler.pkl`, `encoder.pkl`, `feature_columns.pkl`, `pca.pkl`
4. `ml/scripts/train_model.py`
   - reads the PCA-transformed `feature_dataset.csv`
   - evaluates K-Means for K=2..10
   - **forces `best_k = 5`**
   - writes `kmeans.pkl`, `clustered_dataset.csv`, `elbow_plot.png`
5. `ml/scripts/cluster_analysis.py`
   - joins the cluster labels back to `processed_dataset.csv`
   - writes cluster summaries and metadata
6. Prediction paths:
   - `ml/scripts/predict.py` is used by `/api/repository/analyze`; it correctly
     encodes language only and applies scaler + PCA before K-Means.
   - `app/services/ml_service.py` is used by `/api/ml/predict`; it is **not**
     consistent with training (see finding F7).

## 3. Exact dataset used for training

| File | Rows | Columns | Role |
|---|---:|---:|---|
| `data/raw/repositories.csv` | 250 | 3 | Seed owner/repository/category list |
| `data/raw/repository_dataset.csv` | 250 | 26 | Collected GitHub metadata |
| `data/processed/processed_dataset.csv` | 250 | 26 | Cleaned metadata |
| `data/processed/feature_dataset.csv` | 250 | 27 | PCA output used to fit K-Means |
| `data/processed/clustered_dataset.csv` | 250 | 28 | PCA output + cluster label |

Confirmed facts:

- Exactly **250 repositories**, not more.
- No duplicate `(owner, repository)` rows.
- No missing values in the processed dataset.
- Source category counts: Growing=40, SmallActive=40, Dormant=40, Archived=35,
  New=35, Hobby=35, Enterprise=25.
- Date range: created 2009-05-27 through 2026-06-04; latest `updated_at`
  2026-07-14.
- 38 repositories are archived.

The model is trained on **the 27 PCA columns** in `feature_dataset.csv`, not on
the 26 raw metadata columns.

## 4. Actual feature flow

The PCA input contains **41 features**, not 14:

- 17 raw numeric metadata columns (stars, forks, watchers, subscribers,
  open_issues, size, topics_count, contributors, releases, branches, readme_size,
  has_wiki, has_projects, has_issues, has_pages, archived, disabled)
- 15 engineered features
- 9 language one-hot columns (C, C++, Go, Java, JavaScript, Other, Python, Rust,
  TypeScript)

`StandardScaler` transforms 41 features. `PCA(n_components=0.95)` keeps
**27 components** with **0.9531** cumulative explained variance. K-Means receives
27 features.

Dropped before modeling: `owner`, `repository`, `category`, `language`,
`license`, `created_at`, `updated_at`, `pushed_at`, `default_branch`.

Consequence: **license information is not a model feature**, even though the
root README lists "License Information" under repository features. `category`
is also dropped, so it is not a feature (and is not a source of target leakage).

## 5. Artifact verification

| Artifact | Observed | Expected from current dataset | Verdict |
|---|---|---|---|
| `scaler.pkl` | `StandardScaler`, 41 input features | 41 pre-PCA features | Match |
| `pca.pkl` | 41 inputs, 27 components, EVR sum 0.9531 | `feature_dataset.csv` has 27 columns | Match |
| `kmeans.pkl` | K=5, 27 inputs, `random_state=42`, `n_init=20`, inertia 6592.4549 | 5 clusters on 27 PCs | Match |
| `feature_columns.pkl` | 41 columns | matches scaler/PCA input | Match |
| `encoder.pkl` | one categorical input with 9 language categories | language-only encoding | Match |
| stored labels | `kmeans.labels_` equals `clustered_dataset.csv` labels | exact match | Match |
| stored predictions | `kmeans.predict(feature_dataset)` equals stored labels | exact match | Match |

The artifacts therefore correspond to the checked-in dataset, but they are
**snapshot-dependent**. `engineer_features` computes repository age and recency
with `pd.Timestamp.now()`. Reconstructing the pre-PCA features at different
dates gives:

| Reconstruction date | Max absolute PC difference | Mean absolute PC difference | Min per-PC correlation | K-Means labels match stored |
|---|---:|---:|---:|---|
| 2026-07-14 13:00 UTC | 0.3948 | 0.000555 | 0.99921 | Yes |
| 2026-07-15 00:00 UTC | 0.6754 | 0.023829 | 0.97725 | Yes |
| 2026-12-06 (audit date) | 4.7731 | 0.230752 | 0.86069 | **No** |

The scaler's mean `repository_age_days` implies a fitting reference date around
2026-07-14, within a day of the latest `updated_at`. The exact timestamp cannot be
recovered from the artifacts because age/recency are floored to whole days. The
important finding is that **re-running feature engineering today does not
reproduce today's stored cluster assignments**.

## 6. Existing evaluation script

`ml/scripts/evaluate_model.py`:

- loads `clustered_dataset.csv`
- uses all 27 PC columns as `X`
- computes silhouette, Davies-Bouldin, and Calinski-Harabasz
- reports cluster counts
- refits a separate 2-component PCA for a scatter plot

The metric implementation is correct for the data it receives, but:

- it evaluates labels on the same rows used to fit K-Means and PCA, so it is an
  in-sample score, not a generalization estimate;
- it does not compare K values, algorithms, or seed stability;
- it loads `MODEL_FILE` but never uses it;
- the 2D PCA plot is a visualization projection, not the model's 27-component
  PCA, so distances in the plot are not the model's distances.

## 7. Findings

| ID | Severity | Finding | Evidence / impact |
|---|---|---|---|
| F1 | High | K=5 is forced despite the computed scores. | `train_model.py` disables the silhouette-based selection and sets `best_k = 5`. K=5 is not best on any non-trivial metric. |
| F2 | High | Evaluation is in-sample only. | PCA and K-Means are fitted on all 250 rows; metrics are computed on the same rows. No train/test split, held-out set, or resampling estimate. |
| F3 | High | Date-derived features make the pipeline non-reproducible. | `engineer_features` uses `pd.Timestamp.now()`; re-running today changes PCs and cluster labels (see section 5). |
| F4 | High | GitHub API pagination censors three features. | `contributors`, `releases`, and `branches` all max out at 30. 86/42/35 repositories are at the cap because the collection code does not paginate or set `per_page=100`. |
| F5 | Medium | Redundant/collinear features. | `stars == watchers` in 250/250 rows; `documentation_score == readme_size / 1024` exactly, which is a duplicate direction after scaling; `watchers_per_star` is nearly constant. |
| F6 | Medium | Documentation and feature claims do not match the code. | README lists license as a feature, but `license` is dropped. The dataset is exactly 250, not "250+". Actual pre-PCA feature count is 41 (17 numeric metadata + 15 engineered + 9 one-hot). |
| F7 | High | `/api/ml/predict` uses an inconsistent feature path. | `ml_service.py` omits `branches`/`subscribers` (raises `KeyError: 'branches'`), encodes `language` + `license` with a language-only encoder, and calls K-Means on 41 scaled features without PCA (K-Means expects 27). The main `/api/repository/analyze` path via `predict.py` is consistent. |
| F8 | Medium | The smallest K=5 cluster is fragile. | Deployed sizes are 118/35/69/22/6. In seed-stability runs, the small group can shrink to 1 repository (e.g., seed 2). |
| F9 | Low | Dead code / visualization confusion in `evaluate_model.py`. | Unused `MODEL_FILE`; separate 2D PCA is plotted but not the model PCA. |
| F10 | Low | Terminology. | README calls K-Means "classification"; this is unsupervised clustering, not classification. |
| F11 | Low/Medium | Artifact environment is not pinned to an exact version. | Artifacts were created with scikit-learn 1.9.0; `pyproject.toml` allows `>=1.9.0`, so future versions can change pickle behavior. |
| F12 | Low | Windows console encoding in `ml_service.py`. | Emoji print statements fail on a cp1252 console (`UnicodeEncodeError`) before the feature-path bug is reached. |
| F13 | Low | Cluster labels are joined by row position. | `cluster_analysis.py` assigns `raw_df["cluster"] = cluster_df["cluster"]`; `feature_dataset`/`clustered_dataset` carry no owner/repository keys. It is aligned today (250 rows, same order), but the join is fragile. |
| F14 | Medium | GitHub subresource failures are silently converted to 0. | `collect_data.py` returns 0 when contributors/releases/branches/readme requests fail. A zero can mean "missing/failed request" or "genuine zero", and the dataset cannot distinguish them. |

## 8. Forced K=5 analysis

`train_model.py` computes K=2..10 scores, then overrides the selected K:

```python
# best_k = K[silhouette_scores.index(max(silhouette_scores))]
best_k = 5
```

This is **not methodologically justified by the scores the script itself
computes**. The observed K-Means results are:

| K | Inertia | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---:|---:|---:|---:|---:|
| 2 | 8276.57 | **0.3549** | 1.7332 | **37.57** |
| 3 | 7520.37 | 0.1639 | 1.7892 | 33.01 |
| 4 | 7005.31 | 0.1310 | 2.2692 | 29.56 |
| 5 | 6592.45 | 0.1334 | 2.0742 | 27.30 |
| 6 | 6247.56 | 0.1454 | 1.8706 | 25.64 |
| 7 | 5943.55 | 0.1120 | 1.7681 | 24.44 |
| 8 | 5643.78 | 0.1483 | 1.5932 | 23.81 |
| 9 | 5450.82 | 0.1315 | **1.5484** | 22.55 |
| 10 | 5130.42 | 0.1436 | 1.5648 | 22.87 |

- Best silhouette: **K=2** (0.3549).
- Best Davies-Bouldin: **K=9** (1.5484).
- Best Calinski-Harabasz: **K=2** (37.57).
- Lowest inertia: **K=10**, but inertia decreases monotonically and is not a
  standalone selection criterion.

K=5 ranks **6th of 9** by silhouette, **8th of 9** by Davies-Bouldin, and **4th
of 9** by Calinski-Harabasz. No metric selects K=5.

A fixed K=5 can still be defensible as a **pre-specified business/interpretability
segmentation**, but that is a different claim from "best K" or "optimal
clustering". The current code and README do not document such a rationale, and
the printed `Best K = 5` line is misleading.

## 9. Algorithm comparison and stability

All algorithms were evaluated on the same checked-in 27-PC matrix.

Best K=2 result per algorithm:

| Algorithm | K | Silhouette | Davies-Bouldin | Calinski-Harabasz | Sizes |
|---|---:|---:|---:|---:|---|
| K-Means | 2 | 0.3549 | 1.7332 | 37.57 | 223/27 |
| Agglomerative (Ward) | 2 | **0.3789** | 1.8835 | 36.77 | 222/28 |
| Gaussian Mixture (full covariance) | 2 | 0.3621 | 1.7609 | 37.47 | 27/223 |

At K=5 the results are weak for every algorithm:

| Algorithm | K | Silhouette | Davies-Bouldin | Sizes |
|---|---:|---:|---:|---|
| K-Means | 5 | 0.1334 | 2.0742 | 118/35/69/22/6 |
| Agglomerative (Ward) | 5 | 0.1166 | 2.1865 | 22/119/70/33/6 |
| Gaussian Mixture | 5 | 0.1050 | 2.2441 | 25/22/36/131/36 |

K=2 is the strongest silhouette result in all three algorithms, but it is a coarse
split (about 27 high-activity repositories versus 223 others), not a rich
five-segment taxonomy. K=5 improves granularity at the cost of weak separation.
K=9 wins Davies-Bouldin for K-Means, but its silhouette is only 0.1315 and it
contains singleton clusters. The metrics do not agree on a single "correct" K,
and the data does not show strong cluster structure at K=5.

K=5 seed stability (30 seeds, `n_init=20`):

- Mean silhouette: **0.1299 ± 0.0124** (min 0.0990, max 0.1395)
- Mean inertia: **6605.72 ± 32.92**
- ARI versus seed-42 reference: **0.8309 ± 0.1515** (min 0.4926, max 1.0)
- Mean pairwise ARI: **0.7878** (min 0.4759)
- Exactly identical reference partition: **1/30 runs**
- Unique partitions observed: **27**

Interpretation: initialization stability is moderate, not perfect. Some seeds
converge to a different local optimum and produce materially different cluster
sizes (including a 1-repository cluster). This does not invalidate the deployed
model, but it weakens any claim that the five clusters are uniquely determined.

The deployed clusters also mostly recover the curated source categories used to
build the dataset. For example, cluster 1 is 97.1% Hobby, cluster 3 is 95.5%
Enterprise, cluster 2 is 47.8% Archived + 36.2% Growing, and cluster 0 is 33.9%
Dormant + 27.1% New + 26.3% SmallActive. The K=2 solution puts 25 of 25
Enterprise repositories (plus one Dormant and one Growing repository) into the
small high-activity group. This is not independent validation of the clusters;
the categories were defined from popularity/activity, so the model is partly
recovering the sampling labels. It does help explain why K=2 is the cleanest
split and why K=5 is interpretable despite weak silhouette.

Limitations: this stability test varies only K-Means initialization. It holds the
data, features, PCA, and K fixed, so it is not a bootstrap, sampling, or temporal
stability test. High ARI would only mean the optimizer is consistent; it would
not prove the clusters are meaningful.

## 10. Is K=5 supported?

**No, not by the current experimental evidence.**

- It is not the best K by silhouette or Calinski-Harabasz (K=2 is).
- It is not the best K by Davies-Bouldin (K=9 is).
- Its silhouette (0.1334) is weak by the usual rule of thumb (< 0.25).
- The same pattern holds for Agglomerative and GMM at K=5 (0.1166 and 0.1050).
- Its smallest cluster has only 6 repositories and can collapse to 1 under
  different seeds.
- The evidence is in-sample and time-snapshot-specific.

K=5 is **defensible only as a fixed, pre-declared product segmentation** chosen
for interpretability. It is not defensible as an empirically optimal or
metric-selected clustering, and it should not be described as "best K" without a
stated non-statistical rationale.

The strongest statistical alternative is K=2, but it is a coarse outlier/rest
split rather than a useful five-profile taxonomy. The honest conclusion is that
this dataset does not support a strong five-cluster structure under the current
features and preprocessing.

## 11. Fixes to make before using these results in resume/public claims

1. **Change the K=5 claim.** Call it a fixed segmentation, not "best K". If you
   want a data-driven K, report the metric conflicts and use K=2, or justify K=5
   with an explicit product rationale.
2. **Fix the date dependency.** Store a `reference_date` in the artifacts and use
   it for all age/recency features. Retrain from a frozen snapshot. Current
   retraining is not reproducible.
3. **Fix API pagination and silent failures.** Request `per_page=100` and
   paginate, or explicitly document that contributors/releases/branches are
   capped at 30. Log subresource failures and distinguish them from genuine
   zeros. Do not claim uncapped contributor counts.
4. **Fix `/api/ml/predict`.** Make `ml_service` use the same feature schema as
   `predict.py`, encode language only (or retrain with license), and apply PCA
   before K-Means. Add an integration test with a real GitHub payload.
5. **Remove or justify duplicate features.** `watchers` duplicates `stars`;
   `documentation_score` duplicates `readme_size/1024`. Consider log1p transforms
   for heavy-tailed counts and robust scaling.
6. **Add an out-of-sample or resampling evaluation.** At minimum, use bootstrap
   stability or a train/test split; do not report only in-sample silhouette.
7. **Align documentation with code.** Either use license as a feature or remove
   it from the README feature list. State the exact repository count (250) and
   actual feature counts (41 pre-PCA, 27 PCs).
8. **Pin artifact versions.** Record Python/scikit-learn/pandas/numpy versions
   alongside the pickles and test artifact loading in CI.
9. **Fix Windows console output** in `ml_service.py` if Windows support matters.
10. **Add a regression test** that `kmeans.predict(feature_dataset)` reproduces
    `clustered_dataset.csv` exactly.
11. **Join on keys, not row position.** Carry `owner`/`repository` through the
    feature and cluster datasets, or merge cluster labels back on those keys
    instead of assigning them positionally.

## 12. Reproduce the evaluation

From `server/`:

```bash
python -m ml.scripts.evaluation_benchmark
```

If using the project environment:

```bash
uv run python -m ml.scripts.evaluation_benchmark
```

Results are written to `server/ml/evaluation_results/`:

- `k_selection.csv`
- `algorithm_comparison.csv`
- `stability_analysis.csv`
- `evaluation_results.json`
- `evaluation_results_<timestamp>.json`

The script is read-only with respect to `server/ml/artifacts/`.
