# Feature Engineering and Data-Quality Experiments

Read-only experiment on the OSRA K-Means pipeline. The production training
script, deployed model artifacts, API code, and frontend were **not** modified.
The checked-in baseline is preserved and re-evaluated as an anchor.

- Script: `server/ml/scripts/feature_experiments.py`
- Console report: `server/ml/feature_experiments/console_output.txt`
- Machine-readable results: `server/ml/feature_experiments/experiment_results.json`
  plus the CSV files in the same directory.
- Related prior audit: `server/ml/EVALUATION_AUDIT.md`

---

## 12. Fresh uncapped-dataset re-evaluation

On 2026-12-08, V0-V7 were re-evaluated on
`server/ml/data/processed/processed_dataset_fresh.csv` using the shared feature
transformer and snapshot timestamp `2026-12-08T08:54:37.934183+00:00`.

Run the experiment explicitly with:

```powershell
python -m ml.scripts.feature_experiments --input-dataset ml/data/processed/processed_dataset_fresh.csv
```

This creates an isolated directory under
`server/ml/feature_experiments/fresh_dataset_<timestamp>/` and does not replace
the previous experiment files.

### 12.1 Data checks

| Check | Result |
|---|---:|
| Repositories | 248 |
| Processed columns | 40 |
| Numeric/engineered features | 32 |
| Plus language one-hots | 9 |
| Total V0 features | 41 |
| NaN in numeric raw/model features | 0 |
| Infinite engineered values | 0 |
| Duplicate owner/repository rows | 0 |
| Collection metadata in matrix | 0 |

The snapshot timestamp is used for repository age and recency features.
Collection identifiers and metadata (`snapshot_timestamp`, collection status,
page counts, and completeness columns) are excluded by the shared transformer.

Heavy-tailed distributions remain present in stars, forks, subscribers,
open issues, repository size, readme size, contributor/release/branch counts,
and derived ratios. V2 and the capped/log variants apply log1p to qualifying
features, while V3 and V6 retain no capped-related fields. The audit identified
`stars`/`watchers` and `readme_size`/`documentation_score` as exact duplicates,
`days_since_last_update`/`update_recency_score` and
`days_since_last_commit`/`commit_recency_score` as monotone duplicates, and
`disabled` as a constant column.

### 12.2 V0-V7 at K=5

| Variant | PCs | Silhouette | DB | CH | Cluster sizes | Stability mean ARI | Stability min ARI |
|---|---:|---:|---:|---:|---|---:|---:|
| V0 | 27 | 0.1786 | 1.5508 | 27.24 | 36/7/181/22/2 | 0.5603 | 0.4415 |
| V1 | 25 | 0.0994 | 2.1840 | 25.57 | 20/75/54/95/4 | 0.7357 | 0.1763 |
| V2 | 24 | 0.1426 | 1.9186 | 36.23 | 19/44/69/36/80 | 0.8961 | 0.7082 |
| V3 | 23 | 0.1174 | 2.0697 | 28.45 | 90/35/97/5/21 | 0.6651 | 0.3784 |
| V4 | 20 | 0.1267 | 2.1589 | 28.63 | 36/64/70/35/43 | 0.9608 | 0.6949 |
| V5 | 21 | 0.1361 | 1.9817 | 36.07 | 69/43/64/36/36 | **0.9975** | **0.9769** |
| V6 | 18 | **0.1590** | **1.8640** | **43.45** | **63/72/41/36/36** | 0.9908 | 0.9657 |
| V7 | 17 | 0.1520 | 1.9969 | 35.09 | 70/64/36/43/35 | 0.9730 | 0.9497 |

At K=2, V0 has the highest silhouette (0.4036) but splits 26/222, making that
separation highly unbalanced. V3 also separates strongly (0.3714, 223/25).
V6 has the strongest two-cluster CH (74.83), a 102/146 split, and higher
log1p/comparative separation (silhouette 0.2141).

### 12.3 Fresh baseline and V6 comparisons

Fresh V0 differs materially from the previous 250-row baseline:

| Metric | Old V0 | Fresh V0 |
|---|---:|---:|
| K=5 silhouette | 0.1333 | 0.1786 |
| K=5 Davies-Bouldin | 2.0748 | 1.5508 |
| K=5 Calinski-Harabasz | 27.29 | 27.24 |
| K=5 sizes | 118/35/69/22/6 | 36/7/181/22/2 |
| Stability mean ARI | 0.8330 | 0.5603 |

The fresh V0's higher silhouette and DB score do not indicate more meaningful
structure: its dominant K=5 cluster contains 181/248 repositories and seed
stability is much poorer.

| Metric | Old V6 | Fresh V6 |
|---|---:|---:|
| PCs | 18 | 18 |
| Cumulative EVR | 0.9549 | 0.9564 |
| K=5 silhouette | 0.1645 | 0.1590 |
| K=5 Davies-Bouldin | 1.8995 | 1.8640 |
| K=5 Calinski-Harabasz | 44.81 | 43.45 |
| K=5 sizes | 43/70/64/36/37 | 63/72/41/36/36 |
| Stability mean ARI | 0.9983 | 0.9908 |
| Stability min ARI | 0.9873 | 0.9657 |

V6 remains highly stable and has the best fresh-data K=5 silhouette, DB, and
CH among the selected balanced variants. V5 is slightly more reproducible
(mean ARI 0.9975 versus 0.9908), but V6 has better K=5 separation and a less
skewed cluster-size distribution.

### 12.4 Category diagnostics

Categories are sampling strata, not ground truth. For the fresh data:

| Variant | Category silhouette | K=5 ARI | K=5 NMI |
|---|---:|---:|---:|
| V0 | 0.0451 | 0.1893 | 0.5005 |
| V1 | 0.0121 | 0.4078 | 0.5785 |
| V2 | 0.0892 | 0.4753 | 0.6493 |
| V3 | 0.0649 | 0.3926 | 0.6111 |
| V4 | 0.0805 | 0.6018 | 0.7403 |
| V5 | 0.0926 | 0.6080 | 0.7458 |
| V6 | 0.1050 | 0.6268 | 0.7685 |
| V7 | 0.0941 | 0.6018 | 0.7403 |

V6 has the strongest category alignment, but category agreement is not used to
rank variants as ground-truth quality. This alignment is also a caution:
interpretability gains may partly reflect recovery of sampling strata.

### 12.5 Recommendation

**V6 remains the most promising K=5 variant for the fresh dataset**, based on
the combined K=5 separation, cluster balance, stability, and equal-dimensional
comparisons. It has 18 PCs and all five fresh-data clusters have at least 36
repositories. V5 is the stability-first option with mean ARI 0.9975, and V7 is
the simplest option with 17 PCs and still strong stability (0.9730), but both
give less balanced or lower-separation K=5 results than V6.

The 0.1590 fresh K=5 silhouette remains below a common 0.25 rule-of-thumb, so
the clusters should be presented as in-sample segments rather than strong
discovered ground-truth classes.
## 1. Purpose and scope

The prior evaluation established that the deployed K=5 model has weak
separation and moderate seed stability. This experiment asks a narrower
question:

> Can the feature set and data quality be improved **without changing the
> production pipeline**, and what are the trade-offs?

The experiment:

1. Audits the 41 pre-PCA features for skew, outliers, redundancy, and
   low-information content.
2. Rebuilds the feature matrix from `processed_dataset.csv` using a fixed
   reference date.
3. Compares eight feature variants under identical preprocessing:
   `StandardScaler` → `PCA(n_components=0.95, random_state=42)` →
   `KMeans(K=2..10, random_state=42, n_init=20)`.
4. Reports Silhouette, Davies-Bouldin (DB), Calinski-Harabasz (CH), and
   cluster-size distributions.
5. Checks K=5 seed stability (30 seeds) and an equal-dimensionality
   sensitivity case.
6. Investigates GitHub API caps, zero-inflation, time-derived features, and
   the curated `category` column.

The deployed baseline is also evaluated directly from the checked-in
`feature_dataset.csv` (250 × 27 PCs) so the comparison has an exact anchor.

---

## 2. Reproducibility

### Reference date

`ml/utils/feature_transformer.py` uses `pd.Timestamp.now()` for age and
recency features. That makes the feature matrix depend on when the pipeline
runs. The checked-in snapshot's latest `updated_at` is
`2026-07-14 12:26:20 UTC`. Age/recency values are floored to whole days, so
the exact original timestamp cannot be recovered.

This experiment fixes:

```text
REFERENCE_DATE = 2026-07-14T13:00:00+00:00
```

Rebuilding V0 at this date and comparing with the checked-in PCs gives:

| Check | Value |
|---|---:|
| Max absolute PC difference | 0.3112 |
| Mean absolute PC difference | 0.0178 |
| Minimum per-PC correlation | 0.9977 |
| K=5 labels identical to checked-in model | True |
| K=5 label agreement | 1.0000 |
| K=5 label ARI | 1.0000 |

The reconstruction is not bit-identical, but it reproduces the checked-in
K=5 partition exactly. This anchors the variant comparison to the deployed
model.

### Command

From `server/`:

```powershell
C:\Users\ELCOT\AppData\Local\Temp\opencode\osra-eval-venv\Scripts\python.exe -m ml.scripts.feature_experiments
```

The isolated environment used Python 3.12.0, scikit-learn 1.9.0,
pandas 3.1.2, numpy 2.5.5, and scipy 1.18.1.

### Determinism

- K-Means: `random_state=42`, `n_init=20`.
- PCA: `random_state=42`, `n_components=0.95`.
- Stability: seeds `[42, 0..28]`, `n_init=20`.
- Log rule: non-binary, minimum ≥ 0, skewness > 1.0.
- Reference date fixed as above.

---

## 3. Dataset and baseline features

| Item | Value |
|---|---:|
| Repositories | 250 |
| Missing values | 0 |
| Duplicate owner/repository rows | 0 |
| Raw numeric features | 17 |
| Engineered features | 15 |
| Language one-hot features | 9 |
| Total pre-PCA features | 41 |
| Deployed PCA components | 27 |
| Deployed cumulative EVR | 0.9530 |

The deployed baseline (`feature_dataset.csv`, 27 PCs) re-evaluated with the
same K-Means configuration produces:

| K=5 metric | Value |
|---|---:|
| Silhouette | 0.1334 |
| Davies-Bouldin | 2.0742 |
| Calinski-Harabasz | 27.30 |
| Cluster sizes | 118 / 35 / 69 / 22 / 6 |

`KMeans` fit on the checked-in 27 PCs exactly reproduces the stored labels in
`clustered_dataset.csv` (ARI = 1.0000, identical = True). This confirms the
benchmark is comparing against the actual deployed partition.

---

## 4. Feature audit

Full per-feature statistics are in
`server/ml/feature_experiments/feature_audit.csv`. The high-level findings:

### 4.1 Skew and outliers

The data is heavily right-skewed. The most extreme non-binary features:

| Feature | Skew | Kurtosis | IQR outliers | Max |
|---|---:|---:|---:|---:|
| `stars_per_contributor` | 14.49 | 221.62 | 38 | 239,424 |
| `size` | 11.73 | 151.00 | 37 | 12,747,947 |
| `open_issues` | 10.44 | 117.75 | 43 | 24,439 |
| `stars_per_day` | 8.42 | 77.11 | 41 | 1,643.35 |
| `contributors_per_day` | 7.62 | 74.69 | 21 | 0.39 |
| `subscribers_per_star` | 7.22 | 64.50 | 22 | 1.08 |
| `releases_per_year` | 6.84 | 60.16 | 31 | 142.21 |
| `readme_size` | 5.55 | 34.77 | 31 | 357,266 |
| `documentation_score` | 5.55 | 34.77 | 31 | 348.89 |
| `days_since_last_update` | 3.97 | 17.42 | 48 | 1,642 |
| `issues_per_star` | 3.67 | 18.28 | 38 | 0.38 |
| `fork_star_ratio` | 3.38 | 17.04 | 15 | 1.69 |

A small number of very popular repositories dominate the tails. `StandardScaler`
alone does not remove that shape, and K-Means is distance-based, so this
motivates the log1p variants.

### 4.2 Redundancy and near-redundancy

The audit reports pairs with |Pearson| or |Spearman| ≥ 0.95:

| Feature A | Feature B | Pearson | Spearman | Relationship |
|---|---|---:|---:|---|
| `stars` | `watchers` | 1.0000 | 1.0000 | exact duplicate |
| `stars` | `watchers_per_star` | 0.2769 | 1.0000 | deterministic monotone function of stars |
| `watchers` | `watchers_per_star` | 0.2769 | 1.0000 | strong correlation |
| `readme_size` | `documentation_score` | 1.0000 | 1.0000 | exact linear duplicate (`readme_size / 1024`) |
| `days_since_last_update` | `update_recency_score` | −0.4736 | −1.0000 | monotone duplicate (`1 / (x + 1)`) |
| `days_since_last_commit` | `commit_recency_score` | −0.3378 | −1.0000 | monotone duplicate (`1 / (x + 1)`) |
| `releases` | `releases_per_year` | 0.3804 | 0.9597 | ratio derived from releases |

Additional exact facts:

- `stars == watchers` for **250 / 250** repositories. The GitHub
  `watchers_count` field mirrors `stargazers_count`; it is not the subscriber
  count. `subscribers` is the separate field.
- `documentation_score` is exactly `readme_size / 1024`; it contains no
  independent README content or quality information.
- `disabled` is constant 0.
- `watchers_per_star` is effectively `stars / (stars + 1)` because
  `watchers == stars`, so it is a monotone re-encoding of `stars`.
- `update_recency_score` and `commit_recency_score` are monotone inverses of
  the corresponding day counts.
- `has_issues` is 1 for 93.6% of repositories; it is a near-constant binary.

### 4.3 Low-information features

| Feature | Issue |
|---|---|
| `disabled` | Constant 0 (zero variance) |
| `has_issues` | 93.6% ones |
| `has_pages` | 52 / 250 ones (20.8%) |
| `has_wiki` | Sparse binary |
| `has_projects` | Sparse binary |
| `language_C`, `language_C++`, `language_Rust` | 6, 6, 5 repositories respectively |

After standardization, rare binaries get inflated variance and can dominate
Euclidean distance. This is why the selected variant drops the rarest language
one-hots and `has_issues`.

---

## 5. Feature variants

All variants are rebuilt from `processed_dataset.csv`. Dropped columns are
removed before scaling. The log1p rule is applied to non-binary, non-negative
features with skew > 1.0.

| Variant | Description | Input features | Log1p columns | Dropped | PCA components | Cumulative EVR |
|---|---|---:|---:|---:|---:|---:|
| V0 | Baseline (production feature set) | 41 | 0 | 0 | 27 | 0.9530 |
| V1 | Remove redundant / constant | 35 | 0 | 6 | 26 | 0.9584 |
| V2 | Log1p all qualifying features | 41 | 22 | 0 | 24 | 0.9546 |
| V3 | Drop API-capped features | 34 | 0 | 7 | 23 | 0.9519 |
| V4 | Remove redundant + drop capped + log1p | 28 | 13 | 13 | 20 | 0.9504 |
| V5 | Drop capped + log1p | 34 | 16 | 7 | 21 | 0.9519 |
| **V6** | **Drop capped + log1p + drop rare languages + `has_issues`** | **30** | **16** | **11** | **18** | **0.9549** |
| V7 | V6 plus remove redundant | 24 | 13 | 17 | 17 | 0.9547 |

### Columns dropped per variant

- **V1:** `watchers`, `documentation_score`, `watchers_per_star`, `disabled`,
  `update_recency_score`, `commit_recency_score`.
- **V3/V5/V6:** `contributors`, `releases`, `branches`,
  `stars_per_contributor`, `contributors_per_day`, `releases_per_year`,
  `contributors_per_branch`.
- **V6 adds:** `has_issues`, `language_C`, `language_C++`, `language_Rust`.
- **V4/V7:** the relevant union of the above.

### Why drop the capped features?

`collectors/collect_data.py` does not paginate subresources and uses GitHub's
default page size. As a result:

| Feature | Max observed | At cap 30 | Share of repositories |
|---|---:|---:|---:|
| `contributors` | 30 | 86 | 34.4% |
| `releases` | 30 | 42 | 16.8% |
| `branches` | 30 | 35 | 14.0% |

These are censored counts, not true counts. Derived ratios inherit the
censoring. Log1p cannot recover information above 30.

---

## 6. K-Means results, K=2..10

Full tables are in `server/ml/feature_experiments/k_selection_by_variant.csv`.
The console report prints every K for every variant. Key values:

### 6.1 Best value across K=2..10 (per variant, per metric)

| Variant | Best Silhouette (K) | Best DB (K) | Best CH (K) |
|---|---|---|---|
| V0 baseline | 0.3548 (2) | 1.5655 (10) | 37.56 (2) |
| V1 remove redundant | 0.3231 (2) | 1.6674 (9) | 30.02 (2) |
| V2 log1p | 0.2008 (2) | 1.7798 (10) | 67.14 (2) |
| V3 drop capped | **0.3700 (2)** | **1.4562 (7)** | 43.05 (2) |
| V4 all fixes | 0.1762 (9) | 1.5452 (9) | 50.84 (2) |
| V5 drop capped + log1p | 0.2010 (2) | 1.6738 (10) | 66.15 (2) |
| **V6 selected** | 0.2161 (2) | 1.7067 (2) | **77.00 (2)** |
| V7 minimal all-fixes | 0.1850 (2) | 1.6259 (10) | 60.12 (2) |

No metric selects K=5 as its optimum. Silhouette and CH prefer K=2 in almost
every variant; DB prefers higher K. K=5 is a product constraint, not a
data-driven optimum. This is consistent with the prior evaluation audit.

### 6.2 K=5 comparison (deployed use case)

| Variant | Features | PCs | Silhouette | Davies-Bouldin | Calinski-Harabasz | Cluster sizes | ARI vs category |
|---|---:|---:|---:|---:|---:|---|---:|
| V0 baseline | 41 | 27 | 0.1333 | 2.0748 | 27.29 | 118/35/69/22/6 | 0.3480 |
| V1 remove redundant | 35 | 26 | 0.1162 | 2.0014 | 21.65 | 59/39/24/127/1 | 0.2417 |
| V2 log1p | 41 | 24 | 0.1332 | 2.1221 | 35.68 | 36/33/49/68/64 | 0.4923 |
| V3 drop capped | 34 | 23 | 0.1341 | 2.0145 | 28.17 | 25/75/105/10/35 | 0.4117 |
| V4 all fixes | 28 | 20 | 0.1197 | 2.1560 | 29.12 | 60/48/36/36/70 | 0.6227 |
| V5 drop capped + log1p | 34 | 21 | 0.1366 | 1.9958 | 37.18 | 43/70/64/37/36 | 0.6202 |
| **V6 selected** | **30** | **18** | **0.1645** | **1.8995** | **44.81** | **43/70/64/36/37** | **0.6202** |
| V7 minimal all-fixes | 24 | 17 | 0.1520 | 1.9870 | 35.78 | 45/36/36/70/63 | 0.6189 |

V6 improves all three internal metrics over the baseline at K=5 and has the
most balanced clusters (smallest cluster 36 vs baseline 6; largest share
70/250 = 28% vs baseline 118/250 = 47%).

### 6.3 Equal-dimensionality sensitivity

The primary comparison uses PCA(0.95), so each variant has a different number
of PCs. To check whether dimensional freedom explains the ranking, every
variant was re-projected onto 17 PCs (the smallest primary dimensionality) and
K=5 was re-run:

| Variant | PCs | Silhouette | Davies-Bouldin | Calinski-Harabasz | Cluster sizes |
|---|---:|---:|---:|---:|---|
| V0 baseline | 17 | 0.1650 | **1.8336** | 34.83 | 35/118/68/6/23 |
| V1 remove redundant | 17 | 0.1509 | 1.8873 | 28.77 | 70/128/6/25/21 |
| V2 log1p | 17 | 0.1551 | 1.9992 | 42.50 | 69/36/68/38/39 |
| V3 drop capped | 17 | 0.1421 | 1.8176 | 34.84 | 113/4/36/74/23 |
| V4 all fixes | 17 | 0.1318 | 2.0709 | 31.58 | 60/48/36/36/70 |
| V5 drop capped + log1p | 17 | 0.1460 | 1.9263 | 40.90 | 42/37/70/36/65 |
| **V6 selected** | **17** | **0.1692** | 1.8713 | **46.06** | **43/70/37/36/64** |
| V7 minimal all-fixes | 17 | 0.1520 | 1.9870 | 35.78 | 45/36/36/70/63 |

At equal dimensionality, V6 still has the best silhouette and CH. V0 is
slightly better on DB (1.8336 vs 1.8713), so the win is not universal. The
equal-dimension result also shows why the main table must be read with care:
V0's K=5 silhouette rises from 0.1333 (27 PCs) to 0.1650 (17 PCs).

---

## 7. K=5 seed stability

Thirty K-Means seeds (`42, 0..28`), `n_init=20`, same data, features, PCA, and
K. ARI compares each run to the seed-42 reference; pairwise ARI compares all
pairs of runs.

| Variant | Sil mean | Sil std | ARI mean | ARI std | ARI min | Pairwise ARI | Identical | Unique partitions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 baseline | 0.1292 | 0.0141 | 0.8330 | 0.1474 | 0.4965 | 0.7933 | 1/30 | 27 |
| V1 remove redundant | 0.1082 | 0.0132 | 0.4550 | 0.1735 | 0.3034 | 0.6750 | 1/30 | 30 |
| V2 log1p | 0.1343 | 0.0035 | 0.9173 | 0.0896 | 0.6834 | 0.8709 | 1/30 | 24 |
| V3 drop capped | 0.1355 | 0.0211 | 0.5746 | 0.2375 | 0.3106 | 0.6102 | 1/30 | 25 |
| V4 all fixes | 0.1241 | 0.0063 | 0.9480 | 0.0765 | 0.7011 | 0.9176 | 11/30 | 11 |
| V5 drop capped + log1p | 0.1364 | 0.0008 | 0.9969 | 0.0074 | 0.9702 | 0.9943 | 25/30 | 4 |
| **V6 selected** | **0.1643** | **0.0005** | **0.9983** | **0.0043** | **0.9873** | **0.9970** | **26/30** | **2** |
| V7 minimal all-fixes | 0.1521 | 0.0007 | 0.9944 | 0.0248 | 0.8619 | 0.9889 | 26/30 | 3 |

The baseline produces 27 distinct partitions across 30 seeds and its worst run
has ARI 0.4965. V6 produces essentially one partition (26/30 identical) and
its worst run has ARI 0.9873.

This is an optimizer-stability result only. It holds data, features, PCA, and
K fixed, so it says nothing about sampling or temporal stability.

---

## 8. Category diagnostics (descriptive only)

The curated `category` column is **not** a model feature and **not** ground
truth. It was used to build the 250-repository sample and is strongly
correlated with popularity/activity. ARI/NMI against it describe how closely a
clustering happens to recover those sampling strata; they are not validation
metrics.

### 8.1 Category composition

| Category | Count | Median stars | Median forks | Median contributors |
|---|---:|---:|---:|---:|
| Archived | 35 | 36,073 | 6,675 | 30 |
| Dormant | 40 | 13,869 | 2,588 | 11 |
| Enterprise | 25 | 273,260 | 44,527 | 30 |
| Growing | 40 | 9,960 | 1,176 | 30 |
| Hobby | 35 | 50 | 13 | 1 |
| New | 35 | 99 | 8 | 1 |
| SmallActive | 40 | 500 | 70 | 3 |

### 8.2 Category silhouette and K=5 ARI/NMI

| Variant | Category silhouette | K=5 ARI vs category | K=5 NMI vs category |
|---|---:|---:|---:|
| V0 baseline | 0.0604 | 0.3480 | 0.5714 |
| V1 remove redundant | 0.0253 | 0.2417 | 0.4598 |
| V2 log1p | 0.0892 | 0.4923 | 0.6339 |
| V3 drop capped | 0.0677 | 0.4117 | 0.6210 |
| V4 all fixes | 0.0766 | 0.6227 | 0.7638 |
| V5 drop capped + log1p | 0.0897 | 0.6202 | 0.7619 |
| **V6 selected** | **0.1022** | **0.6202** | **0.7619** |
| V7 minimal all-fixes | 0.0905 | 0.6189 | 0.7673 |

### 8.3 V6 K=5 cluster × category

| Cluster | Archived | Dormant | Enterprise | Growing | Hobby | New | SmallActive | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 24 | 17 | 0 | 0 | 2 | 43 |
| 1 | 0 | 0 | 0 | 0 | 0 | 34 | 36 | 70 |
| 2 | 0 | 40 | 1 | 21 | 0 | 0 | 2 | 64 |
| 3 | 0 | 0 | 0 | 0 | 35 | 1 | 0 | 36 |
| 4 | 35 | 0 | 0 | 2 | 0 | 0 | 0 | 37 |

Compare with the baseline K=5:

| Cluster | Archived | Dormant | Enterprise | Growing | Hobby | New | SmallActive | Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 40 | 0 | 13 | 1 | 32 | 31 | 118 |
| 1 | 0 | 0 | 0 | 0 | 34 | 1 | 0 | 35 |
| 2 | 33 | 0 | 0 | 25 | 0 | 2 | 9 | 69 |
| 3 | 0 | 0 | 21 | 1 | 0 | 0 | 0 | 22 |
| 4 | 1 | 0 | 4 | 1 | 0 | 0 | 0 | 6 |

V6 separates Hobby, New+SmallActive, Archived, Dormant+Growing, and
Enterprise+Growing into five mostly disjoint groups. This is cleaner than the
baseline, but it also means the variant is closer to reproducing the sampling
strata. That is a real trade-off, not a free win.

The K=2 composition explains why silhouette is highest at K=2: the data
splits into a large mixed/low-activity group and a small high-activity group.
For the baseline, cluster 1 is 25 Enterprise + 1 Dormant. For V6, K=2 instead
splits high-activity (Archived + Dormant + Enterprise + Growing) from
low-activity (Hobby + New + most SmallActive), which is a more balanced and
more categorical split.

---

## 9. Data-quality investigation

### 9.1 GitHub API caps and pagination

The capped fields are the largest single data-quality problem:

- `contributors`, `releases`, and `branches` are censored at 30.
- 34.4% / 16.8% / 14.0% of repositories are at the cap.
- All derived ratios inherit the censoring.

`collectors/collect_data.py` does not follow GitHub's `Link` pagination and
does not set `per_page=100`. Recommended fixes:

1. Set `per_page=100` and follow `Link: rel="next"` for contributors,
   releases, and branches.
2. Or use GraphQL / repository statistics endpoints for counts.
3. Record the HTTP status per subresource and distinguish:
   - genuine zero,
   - failed/rate-limited/forbidden call,
   - capped page.
4. Add retry/backoff and conditional requests.

Until pagination is fixed, dropping capped features (V3/V5/V6) is safer than
using censored values. Once fixed, retest V5/V6 without dropping them, and
consider adding `at_cap` indicators (e.g. `contributors >= 30`) as a
transitional representation.

### 9.2 Zero-inflation and possible fetch failures

| Feature | Zeros |
|---|---:|
| `releases` | 144 (57.6%) |
| `open_issues` | 46 (18.4%) |
| `subscribers` | 17 (6.8%) |
| `contributors` | 6 (2.4%) |
| `readme_size` | 2 (0.8%) |
| `branches` | 0 |

Some zeros are genuine (a repository can have no releases or open issues).
Others may be failed fetches. The current dataset does not record which is
which, so zero-inflation and missingness are conflated.

### 9.3 Time-derived features

These features depend on wall-clock time:

`repository_age_days`, `days_since_last_update`, `days_since_last_commit`,
`stars_per_day`, `contributors_per_day`, `releases_per_year`,
`commit_recency_score`, `update_recency_score`.

Because the production helper calls `pd.Timestamp.now()`, the same repository
produces different features on different days. Recommended fix: store and use
an explicit snapshot/reference timestamp (e.g. the collection date) alongside
the dataset, and pass it into the transformer instead of calling `now()`.

This experiment's fixed reference date reproduces the checked-in K=5
partition exactly, so the date sensitivity did not change the deployed
clustering for this snapshot. It is still a reproducibility hazard.

### 9.4 `watchers` is not watchers

`stars == watchers` for all 250 rows. GitHub's `watchers_count` mirrors
`stargazers_count`; the separate `subscribers` field is the closest available
proxy for watchers. Keeping both `stars` and `watchers` double-counts
popularity.

### 9.5 Categories are sampling strata

Category medians range from 50 stars (Hobby) to 273,260 stars (Enterprise),
with Dormant at 13,869 and Archived at 36,073. The categories encode
popularity/activity almost directly. They are useful for stratified sampling
and for descriptive diagnostics, but they cannot validate clustering quality.

### 9.6 Dataset size and documentation

- The dataset is exactly 250 repositories; the README's "250+" is imprecise.
- The README says license is used, but `license` is dropped before modeling.
- The prior audit also documented API-path bugs in `ml_service.py`
  (`KeyError: 'branches'`, encoder fitted on language only but called with
  language + license, K-Means called on 41 scaled features instead of 27 PCA
  components) and row-position joins in `cluster_analysis.py`. Those are
  outside this experiment's scope and remain separate findings.

---

## 10. Recommendation

### 10.1 Most promising variant for K=5: V6 "selected"

V6 keeps 30 features and yields 18 PCs (EVR 0.9549). Relative to the deployed
baseline at K=5:

| Metric | Baseline | V6 | Change |
|---|---:|---:|---:|
| Silhouette | 0.1333 | 0.1645 | +0.0312 (+23.4%) |
| Davies-Bouldin | 2.0748 | 1.8995 | −0.1753 (−8.5%) |
| Calinski-Harabasz | 27.29 | 44.81 | +17.52 (+64.2%) |
| Smallest cluster | 6 | 36 | much more balanced |
| Largest cluster share | 47.2% | 28.0% | more balanced |
| Seed-stability ARI (mean) | 0.8330 | 0.9983 | much more stable |
| Identical partitions | 1/30 | 26/30 | much more stable |
| Category ARI (descriptive) | 0.3480 | 0.6202 | closer to sampling strata |

Recipe:

1. Drop `contributors`, `releases`, `branches` and their derived ratios.
2. Drop `has_issues` (near-constant).
3. Drop `language_C`, `language_C++`, `language_Rust` (<10 repositories each).
4. Log1p-transform non-binary, non-negative features with skew > 1.0.
5. Standardize, then PCA with 0.95 variance.

Do **not** drop `watchers`, `documentation_score`, recency scores, etc. in V6,
because the log transform already reduces the harm from their skew and the
variant was selected on the K=5 metrics. V7 removes them too, but loses a
little K=5 separation.

### 10.2 Trade-offs

- **K=5 is still weak.** Silhouette 0.1645 is below the common 0.25
  rule-of-thumb. The improvement is real relative to the baseline, not
  evidence of strong latent structure.
- **V3 is the separation winner at K=2.** Dropping capped features without
  log1p gives the best silhouette (0.3700) and best K=2 CH (43.05), and the
  best DB anywhere (1.4562 at K=7). But its K=5 seed stability is poor
  (ARI 0.5746, one singleton partition in the seed sweep) and its K=5
  clusters are less balanced.
- **V2/V5 buy CH with log1p.** CH at K=2 rises to 67.14 / 66.15, but
  silhouette is lower than V3. CH rewards between-cluster dispersion and is
  not scale-free; it should not be optimized alone.
- **V6 partly reproduces the categories.** Its K=5 ARI vs the curated
  categories is 0.6202 and its category silhouette is 0.1022 (vs 0.0604
  baseline). This may be desirable if the product wants interpretable
  popularity/activity segments, but it also means part of the "improvement"
  is alignment with sampling strata rather than discovery of new structure.
- **V7 is the parsimony option.** 24 features → 17 PCs, K=5 silhouette
  0.1520, stability 0.9944, category ARI 0.6189. Slightly worse separation
  than V6 but simpler and still stable.
- **Capped features may become useful again.** After fixing pagination,
  re-introduce true contributor/release/branch counts and retest. The current
  result should not be read as "these signals are useless".
- **Reference date is inferred.** The fixed anchor reproduces the deployed
  partition exactly, but it is not the exact original pipeline timestamp.
- **All metrics are in-sample.** PCA and K-Means are fit on all 250 rows.
  There is no train/test split, cross-validation, or bootstrap confidence
  interval.
- **Stability is initialization-only.** The 30-seed sweep does not test
  sampling, temporal, or feature-noise stability.

### 10.3 Suggested next steps

1. Fix GitHub pagination and re-collect data; distinguish zeros from errors.
2. Freeze the reference timestamp in the dataset/transformer.
3. Re-run this experiment after re-collection, including at-cap indicators.
4. Add out-of-sample validation (hold-out or bootstrap ARI/silhouette).
5. Reconsider K: every internal metric prefers K=2–4, so K=5 should be
   justified by product requirements, not by these scores.
6. Keep `category` out of the feature matrix; use it only as a descriptive
   diagnostic.
7. Address the separate `ml_service.py` and `cluster_analysis.py` bugs
   documented in the prior audit.

---

## 11. Output files

All under `server/ml/feature_experiments/`:

| File | Contents |
|---|---|
| `console_output.txt` | Full console report from the run |
| `experiment_results.json` | Complete nested results (configuration, audit, variants, stability, crosstabs, limitations) |
| `experiment_results_*.json` | Timestamped snapshot of the same payload |
| `feature_audit.csv` | Per-feature distributions, skew, kurtosis, outliers, caps, notes |
| `redundancy_report.csv` | All pairs with |r| or |rho| ≥ 0.95 |
| `k_selection_by_variant.csv` | K=2..10 metrics, sizes, inertia, ARI/NMI vs category |
| `variant_summary.csv` | Best-across-K and K=5 summary per variant |
| `equal_dimension_k5.csv` | K=5 on a common 17-PC space |
| `stability_by_variant.csv` | 30-seed K=5 stability summary |
| `variant_feature_manifest.csv` | Retained/dropped/logged action per feature per variant |
| `variant_rankings.csv` | Descriptive multi-criteria ranks |
| `category_crosstabs.csv` | K=2 and K=5 cluster × category counts |

---

## 12. What was not modified

- No changes to `ml/scripts/train_model.py`, `evaluate_model.py`,
  `feature_engineering.py`, or `collect_data.py`.
- No changes to `ml/utils/feature_transformer.py`.
- No changes to `ml/artifacts/` or any deployed model.
- No changes to API endpoints or frontend code.
- The checked-in datasets and baseline artifacts are untouched.
