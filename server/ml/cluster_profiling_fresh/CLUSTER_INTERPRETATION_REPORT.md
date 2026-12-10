# Cluster Interpretation Report — V5 vs V6 on the Fresh 248-Repository Dataset

Read-only analysis. No processed/raw datasets, V0–V7 variant definitions,
production model, API code, or deployment artifacts were modified. All outputs
in this directory were produced by
`server/ml/scripts/cluster_profiling_fresh.py`, which imports the existing
variant construction and PCA/KMeans methodology from
`server/ml/scripts/feature_experiments.py` rather than redefining it.

- **Dataset:** `server/ml/data/processed/processed_dataset_fresh.csv` — 248 repositories, 40 columns, 32 numeric model features
- **Snapshot / reference timestamp:** `2026-12-08T08:54:37.934183+00:00`
- **Saved experiment run:** `server/ml/feature_experiments/fresh_dataset_20261208_102458/`
- **Profiling outputs:** this directory (`server/ml/cluster_profiling_fresh/`)
- **Reproduce:** from `server/`, `python -m ml.scripts.cluster_profiling_fresh`

> **Verification:** the script re-fit every K=2–10 model for V5 and V6 and
> **matched the saved `k_selection_by_variant.csv` exactly** (silhouette,
> Davies–Bouldin, Calinski–Harabasz, and cluster sizes), and matched the saved
> K=5 `stability_by_variant.csv` exactly. See `run_manifest.json`.

---

## 1. Executive summary

| Question | Finding |
|---|---|
| Do V5 and V6 produce interpretable segments? | **Yes.** At K=5 both yield five stable, plainly describable repository archetypes (large-active, archived, dormant mid-size, small-active, hobby/stale). They agree with each other at **ARI 0.9657** — they are essentially the same partition. |
| Does V6 separate better than V5? | **Yes, modestly and consistently.** At K=5 V6 improves silhouette (0.159 vs 0.136), Davies–Bouldin (1.864 vs 1.982) and Calinski–Harabasz (43.45 vs 36.07). The gain survives an equal-dimensionality (17-PC) check: 0.1629 vs 0.1468. |
| Is V6 less stable than V5? | **Only at K=5, and only slightly.** K=5 stability is 0.9908 (V6) vs 0.9975 (V5); the gap is 4–5 boundary repositories. At K=3, 4, 6, 7 V6 is *more* stable than V5, so there is no general stability penalty. |
| Is K=5 sensible? | **Yes.** K=5 is the first K that yields five semantically distinct segments with every cluster ≥36 members and >0.99 stability. K=2 is too coarse, K=4 conflates Archived with Dormant, and K≥6 introduces small/unstable clusters. |
| Final recommendation | **Use V6_selected at K=5 as the primary segmentation.** V5 at K=5 is an acceptable near-equivalent if keeping every original feature is required. Treat the segments as descriptive archetypes, not validated classes. |

The absolute silhouette is low (**0.14–0.16**), so the structure is
**weak-but-real**: the clusters are archetypes along continuous
popularity/activity axes, not crisp natural classes. They should be presented as
"segments that summarise the sample," never as ground-truth categories.

---

## 2. Variant definitions (unchanged)

| Variant | Definition | Input features | PCA components |
|---|---|---|---|
| **V5_drop_capped_log** | Drop API-capped contributors/releases/branches and their derived ratios, then log1p-transform heavily skewed counts | 34 | 21 |
| **V6_selected** | V5 **plus** drop three rare language one-hots (`language_C`=6, `language_C++`=6, `language_Rust`=5) and `has_issues` (234 ones / 14 zeros) | 30 | 18 |

V6 removes four near-constant / very-low-count features. It adds **no new
information**; the measured improvement comes from removing near-noise
dimensions, which gives PCA a cleaner basis (18 components, cumulative EVR
0.9564 vs 21 components, 0.9542 for V5).

Methodology, identical for all variants: `StandardScaler → PCA(n_components=0.95,
random_state=42) → KMeans(n_init=20, random_state=42)`, stability over 30
initialization seeds.

---

## 3. Measured model-selection results

### 3.1 V5_drop_capped_log

| K | Silhouette | Davies–Bouldin | Calinski–Harabasz | Sizes | Min | Largest share | Stability ARI (mean ± sd) | Identical/30 |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.1978 | 1.8515 | 64.19 | 144/104 | 104 | 58.1% | 0.9925 ± 0.0081 | 16/30 |
| 3 | 0.1634 | 1.9862 | 45.97 | 138/36/74 | 36 | 55.6% | 0.9592 ± 0.1324 | 10/30 |
| 4 | 0.1557 | 2.1030 | 40.64 | 98/36/44/70 | 36 | 39.5% | 0.9830 ± 0.0137 | 7/30 |
| **5** | **0.1361** | **1.9817** | **36.07** | **69/43/64/36/36** | **36** | **27.8%** | **0.9975 ± 0.0058** | **25/30** |
| 6 | 0.1441 | 1.7947 | 32.45 | 69/61/36/6/36/40 | 6 | 27.8% | 0.9109 ± 0.0520 | 1/30 |
| 7 | 0.1549 | 1.8346 | 30.33 | 35/60/36/26/28/57/6 | 6 | 24.2% | 0.8633 ± 0.0507 | 1/30 |
| 8 | 0.1690 | 1.6203 | 28.81 | 6/35/34/61/63/34/5/10 | 5 | 25.4% | 0.8076 ± 0.0617 | 1/30 |
| 9 | 0.1486 | 1.8221 | 26.50 | 5/20/36/32/30/60/6/35/24 | 5 | 24.2% | 0.7477 ± 0.0830 | 1/30 |
| 10 | 0.1583 | 1.7730 | 25.90 | 25/40/34/32/29/54/13/10/5/6 | 5 | 21.8% | 0.6517 ± 0.0918 | 1/30 |

### 3.2 V6_selected

| K | Silhouette | Davies–Bouldin | Calinski–Harabasz | Sizes | Min | Largest share | Stability ARI (mean ± sd) | Identical/30 |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.2141 | 1.7189 | 74.83 | 102/146 | 102 | 58.9% | 0.9360 ± 0.0565 | 12/30 |
| 3 | 0.1683 | 1.8074 | 54.30 | 36/138/74 | 36 | 55.6% | 0.9993 ± 0.0022 | 27/30 |
| 4 | 0.1697 | 1.9425 | 48.68 | 36/43/99/70 | 36 | 39.9% | 0.9931 ± 0.0106 | 19/30 |
| **5** | **0.1590** | **1.8640** | **43.45** | **63/72/41/36/36** | **36** | **29.0%** | **0.9908 ± 0.0120** | **15/30** |
| 6 | 0.1717 | 1.7237 | 39.53 | 70/35/35/36/62/10 | 10 | 28.2% | 0.9512 ± 0.0697 | 10/30 |
| 7 | 0.1740 | 1.8318 | 36.67 | 32/26/35/59/35/10/51 | 10 | 23.8% | 0.8902 ± 0.0615 | 1/30 |
| 8 | 0.1557 | 1.7487 | 33.27 | 39/59/25/33/35/18/10/29 | 10 | 23.8% | 0.7616 ± 0.0879 | 1/30 |
| 9 | 0.1582 | 1.7592 | 31.25 | 28/18/53/35/40/22/18/10/24 | 10 | 21.4% | 0.6816 ± 0.0944 | 1/30 |
| 10 | 0.1538 | 1.7752 | 29.78 | 31/27/21/19/37/35/10/7/18/43 | 7 | 17.3% | 0.6802 ± 0.0907 | 1/30 |

### 3.3 Equal-dimensionality K=5 check (17 PCs for every variant)

Because V5 and V6 use different numbers of PCA components, their raw
silhouettes are not perfectly comparable. Re-running K=5 on a common 17-component
basis removes that confound:

| Variant | Silhouette | Davies–Bouldin | Calinski–Harabasz | Sizes | ARI vs category |
|---|---|---|---|---|---|
| V5_drop_capped_log | 0.1468 | 1.9051 | 39.72 | 36/64/42/69/37 | 0.6039 |
| V6_selected | **0.1629** | **1.8338** | **44.58** | 63/72/41/36/36 | 0.6268 |

V6's separation advantage **persists at equal dimension**, so it is not merely an
artifact of using fewer PCs.

---

## 4. Why V6 has slightly weaker K=5 stability

The stability difference is real but localized:

- K=5 mean ARI: **V5 0.9975** vs **V6 0.9908** (both > 0.99).
- Reference-partition agreement: **V5 vs V6 K=5 ARI = 0.9657** — the two models
  assign 96.6% of repositories to corresponding groups.
- Inspecting per-seed label changes (`stability_label_changes.csv`), V5 has
  **2** repositories that ever change cluster across 30 seeds; V6 has **5**.
  In V6 the flippers are `stillwater-sc/universal`,
  `xibosignage/xibo-cms`, `optimatika/ojAlgo`,
  `harismuneer/Library-Management-System-JAVA`, and `conda-forge/miniforge` —
  all small/young ("SmallActive"/"Growing") repos sitting on the boundary
  between the small-active, dormant, and large-active clusters.
- The instability is therefore a **boundary effect on a handful of borderline
  repos**, not a different macro-partition.

Importantly, **V6 is not systematically less stable than V5**. Stability by K:

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| V5 ARI | **0.9925** | 0.9592 | 0.9830 | **0.9975** | 0.9109 | 0.8633 | **0.8076** | **0.7477** | 0.6517 |
| V6 ARI | 0.9360 | **0.9993** | **0.9931** | 0.9908 | **0.9512** | **0.8902** | 0.7616 | 0.6816 | **0.6802** |

V6 is more stable at K=3, 4, 6, 7, and 10; V5 is more stable at K=2, 5, 8, 9.
The frequently quoted "V5 is more stable" conclusion is **specific to K=5**, not
a general property of V5.

**Interpretation:** V6's stability deficit at K=5 is negligible and is the price
of a slightly sharper boundary between small-active and dormant repositories.
It does not undermine the segmentation.

---

## 5. Is V6's separation gain meaningful?

Measured facts:

- At K=5, V6 improves all three internal indices: silhouette +0.023, DB −0.118,
  CH +7.38.
- The improvement holds at equal dimension (17 PCs): silhouette +0.016,
  DB −0.071, CH +4.86.
- V6 achieves the same partition as V5 except for **3 repositories** (per the
  V5×V6 contingency table: 41 stay in large-active, 2 move large→small-active,
  1 moves dormant→small-active).
- The gain is produced by **removing four near-constant features** (C/C++/Rust
  one-hots with 5–6 positives each; `has_issues` with 14 zeros), i.e. by reducing
  noise, not by adding signal.

**Interpretation:** the gain is **real and methodologically justified**, but it is
a *cleaner-measurement* gain, not a *new-structure* gain. It should be described
as "V6 yields a marginally tighter version of the same segmentation," not as
"V6 discovers different/better segments." Absolute separation remains modest
(silhouette ~0.16), so no downstream claim of well-separated classes is
warranted.

---

## 6. K=5 cluster profiles (V6_selected, original features)

Profiles below are computed from `cluster_profiles.csv` on the **original
engineered features**, independent of the PCA coordinates used for clustering.
Cluster labels are KMeans labels (not ordered); "rank" is by median stars.

| Rank | Cluster | n | Dominant category (share) | Median stars | Median forks | Median contributors | Median releases | Median branches | Median open issues | Median size (KB) | Median days since commit | One-line meaning |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 41 | Enterprise (53.7%) | 201,446 | 16,085 | 317 | 17 | 22 | 194 | 64,984 | 0 | **Large, active flagship projects** |
| 2 | 3 | 36 | Archived (94.4%) | 35,750 | 6,202 | 90 | 15 | 8 | 74 | 17,545 | 765 | **Archived / retired projects** |
| 3 | 0 | 63 | Dormant (63.5%) | 12,218 | 2,403 | 14 | 0 | 1 | 38 | 8,139 | 1,937 | **Dormant mid-size projects** |
| 4 | 1 | 72 | SmallActive (54.2%) | 500 | 41 | 2 | 0 | 2 | 3 | 3,401 | 172 | **Small, young, active projects** |
| 5 | 4 | 36 | Hobby (97.2%) | 50 | 13 | 1 | 0 | 1 | 1.5 | 238 | 3,356 | **Hobby / abandoned small repos** |

### Plain-language descriptions and representative repositories

Representatives are the repositories closest to each cluster centroid in the
variant's PCA space (`representative_repositories.csv`); they are *typical*
members, not the most famous ones.

**Cluster 2 — Large, active flagship projects (n=41).** Very high stars, forks,
contributors and open issues; recent commits; typically Enterprise or large
Growing projects. *e.g. `tensorflow/tensorflow`, `practical-tutorials/project-based-learning`, `t8y2/dbx`, `InsertKoinIO/koin`, `ruby-grape/grape`.*

**Cluster 3 — Archived / retired projects (n=36).** Large historical audiences
(high stars/forks/contributors) but **100% archived**; metadata still recent,
last code push ~2 years ago. *e.g. `dnSpy/dnSpy`, `microsoft/MS-DOS`, `maybe-finance/maybe`, `openai/gym`, `atlassian/react-beautiful-dnd`.*

**Cluster 0 — Dormant mid-size projects (n=63).** Mid thousands of stars, modest
contributors, no releases, very old last commit (~5.3 years), but still
discoverable/updated at the metadata level. *e.g. `limetext/lime`, `bang590/JSPatch`, `samratashok/nishang`, `afshinea/stanford-cs-229-machine-learning`, `InterviewMap/CS-Interview-Knowledge-Map`.*

**Cluster 1 — Small, young, active projects (n=72).** Around 500 stars, ~40
forks, very few contributors, recent commits (~6 months), small codebase;
typically SmallActive/New projects. *e.g. `yoshuawuyts/futures-concurrency`, `Vitruves/firemark`, `sthetix/HATS-Tools`, `iHTCboy/iAppStore-SwiftUI`, `facebookresearch/visual_inertial_bundle_adjustment`.*

**Cluster 4 — Hobby / abandoned small repos (n=36).** ~50 stars, 1 contributor,
tiny codebase (~238 KB), last commit ~9 years ago, dominated by the Hobby
category. *e.g. `DomanyDusan/lambda-sql-builder`, `babaktr/musical-instrument-recognition`, `chrishulbert/CHDropboxSync`, `lmacken/unicards`, `mikekelly/hal-rfc`.*

### V5 vs V6 at K=5

The partitions are nearly identical (ARI 0.9657):

| V5 cluster | n | V6 counterpart | Note |
|---|---|---|---|
| 1 | 43 | V6 cluster 2 (41) + 2 to V6 cluster 1 | V5's large-active group is slightly less pure |
| 4 | 36 | V6 cluster 3 (36) | Archived — identical |
| 2 | 64 | V6 cluster 0 (63) + 1 to V6 cluster 1 | Dormant — near-identical |
| 0 | 69 | V6 cluster 1 (72) | Small-active — receives the 3 boundary repos |
| 3 | 36 | V6 cluster 4 (36) | Hobby — identical |

So V6's "better separation" is really **3 boundary reassignments** plus a
cleaner feature basis, not a different taxonomy.

---

## 7. Is K=5 the right choice?

| K | Verdict (V6) | Why |
|---|---|---|
| **2** | Best raw silhouette (0.214) but too coarse | Splits only "large/active" vs "small/inactive" (102/146, largest 58.9%). Not a usable segmentation. |
| **3** | Still coarse | 36/138/74; one cluster holds 55.6% of repos. |
| **4** | Coarse alternative | First balanced solution (min 36, largest 39.9%) but merges **Archived with Dormant/mid-size** into a 99-repo group, conflating "retired on purpose" with "abandoned." |
| **5** | **Recommended** | Five distinct, interpretable archetypes; all clusters ≥36; stability 0.9908; separates Archived from Dormant. |
| **6** | Not recommended | Introduces a fragile 10-repo release-heavy cluster; stability drops to 0.9512. |
| **≥7** | Not recommended | Adds tiny clusters (≤10) and stability falls below 0.9 (0.68–0.89). |

**K=5 is the best practical segmentation.** It is the smallest K at which all
five interpretable profiles appear simultaneously without any cluster below 36
members. The silhouette dip at K=5 relative to K=2/K=4 is expected when splitting
a broad group into finer, still-coherent segments, and is more than offset by the
gain in interpretability and balance.

K=4 is the reasonable **coarser** fallback if conflating Archived and Dormant is
acceptable. K=2 is suitable only for a binary "big/active vs small/inactive"
triage, not for profiling.

---

## 8. Category ARI/NMI — descriptive only

| Variant (K=5) | ARI vs category | NMI vs category | Category silhouette |
|---|---|---|---|
| V5_drop_capped_log | 0.6080 | 0.7458 | 0.0926 |
| V6_selected | 0.6268 | 0.7685 | 0.1050 |

These are **descriptive diagnostics, not validation**. The seven categories
(Archived, Dormant, Enterprise, Growing, Hobby, New, SmallActive) were the
**sampling strata**, and the numeric features encode the same
popularity/activity/archival signals used to define them. The K=5 clusters
therefore recover roughly five of those strata by construction. High ARI/NMI is
a sanity check that the features behave as expected — it is **not** independent
evidence that the clusters are "correct," and the clustering was **not** tuned to
maximise category agreement.

Because only five of the seven strata are recovered, the clusters do **not** map
one-to-one onto the category labels (e.g. "Growing" and "New" are absorbed into
the large-active and small-active clusters).

---

## 9. Limitations

1. **In-sample evaluation.** PCA and KMeans are fit on all 248 rows; metrics are
   computed on the same rows. No train/test split or held-out validation exists.
2. **Small, stratified sample.** 248 repositories selected as sampling strata,
   not a random GitHub sample; segment proportions are not population estimates.
3. **Weak absolute separation.** Silhouette 0.14–0.16 means substantial overlap;
   the clusters are archetypes on continuous axes, not crisp classes.
4. **Mechanical timestamps.** `days_since_last_update` uses `updated_at` while
   `days_since_last_commit` uses `pushed_at`; some dormant/archived repos show
   recent metadata updates but years-old commits. Future-timestamp values were
   clamped to 0; missing timestamps remain NaN and are excluded from means.
5. **Stability = initialization stability only.** The 30-seed ARI varies KMeans
   initialization, not sampling or feature noise. It is not a
   cross-dataset/generalisation measure.
6. **Category agreement is circular.** Categories are strata, not ground truth.

---

## 10. Recommendation

**Primary segmentation: `V6_selected` at K=5.**

Rationale, in order of weight:

1. It yields five distinct, interpretable archetypes, each with ≥36 members
   (63/72/41/36/36).
2. It has the best separation at K=5 and the best equal-dimensionality (17-PC)
   separation (silhouette 0.1629 vs 0.1468; DB 1.8338 vs 1.9051).
3. Its K=5 stability (0.9908) is effectively as good as V5's (0.9975); the gap is
   4–5 boundary repos, and V6 is actually more stable at most other K values.
4. It uses a cleaner feature set, removing four near-constant/noise features
   without discarding information.
5. It eliminates the tiny-cluster problem seen in the V0 baseline (which had a
   2-repo cluster at K=5).

**Acceptable alternative:** `V5_drop_capped_log` at K=5 if the project requires
retaining all original features. It produces a 96.6%-identical partition with the
highest measured K=5 stability. Do **not** switch to K=2 for a higher silhouette;
it is not a useful segmentation. Avoid K≥6 for production profiling because of
small and unstable clusters.

**Framing for downstream use:** present these as **"repository archetypes"** or
**"operational segments"** (flagship-active, archived, dormant, small-active,
hobby), not as validated natural classes. A defensible next step would be
out-of-sample stability on newly collected repositories plus human review of the
five profiles before any product/UI claim is made.

---

## 11. Output files and reproduction

| File | Contents |
|---|---|
| `cluster_profiles.csv` | Per-cluster means/medians for all profiling features, sizes, dominant category |
| `cluster_feature_comparison.csv` | Long-form cluster-vs-overall comparison with log2 fold-change and standardized difference, ranked per cluster |
| `representative_repositories.csv` | Top-5 centroid-nearest repositories per cluster with key original features |
| `cluster_category_diagnostics.csv` | Category composition per cluster with ARI/NMI (descriptive only) |
| `model_selection_comparison.csv` | V5/V6 × K=2–10 metrics, sizes, imbalance flags, stability, V5↔V6 ARI |
| `feature_transform_audit.csv` | Per-variant transform action and raw distribution per feature (supplementary) |
| `stability_label_changes.csv` | Per-repository flip counts across 30 seeds at K=5 (supplementary) |
| `run_manifest.json` | Environment, inputs, verification, configuration |
| `console_output.txt` | Full console log of the profiling run |

Reproduce from `server/`:

```powershell
python -m ml.scripts.cluster_profiling_fresh
```

No production code, datasets, or model artifacts were changed by this analysis.
