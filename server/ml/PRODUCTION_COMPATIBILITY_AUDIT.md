# OSRA Production Inference Compatibility Audit

**Target candidate:** `V6_selected`, K=5, fresh 248-repository dataset
**Audit type:** read-only compatibility audit (no production code, datasets, or artifacts modified)
**Date:** 2026-12-10
**Reference experiments:**
- `server/ml/feature_experiments/fresh_dataset_20261208_102458/`
- `server/ml/cluster_profiling_fresh/`
- Prior pipeline audit: `server/ml/EVALUATION_AUDIT.md`

---

## 0. Scope and constraints

This audit determines what must change to serve the **V6_selected / K=5** segmentation
from the existing OSRA application safely.

Respected constraints:

- Production code was **not** modified.
- No model was trained or serialized for production.
- Existing `server/ml/artifacts/*` files were **not** overwritten.
- No API response contract was changed.
- Every finding below is marked **CONFIRMED** (reproduced or directly evidenced in
  code/artifacts) or **POTENTIAL RISK** (plausible failure/drift that cannot be
  proven without changing code or calling live GitHub).

All file/function/line references are to the repository as it exists at this audit.

---

## 1. Executive summary

The current production model and the V6 K=5 candidate are **not drop-in compatible**.
They differ in feature count (41 vs 30), transform (no log1p vs log1p), PCA output
(27 vs 18 components), and cluster semantics. The current serialized artifacts can
only serve a V0-style pipeline.

More importantly, the repository contains **two divergent inference paths**:

| Path | Endpoint | Behavior | Status |
|---|---|---|---|
| `ml/scripts/predict.py` | `POST /repository/analyze` | Fetches subresources, engineers features, scales, **applies PCA**, predicts | Structurally closest to training; used by the frontend |
| `app/services/ml_service.py` | `POST /ml/predict` | Uses zero placeholders, encodes language+license, scales, **never applies PCA** | **Broken** (three independent failures). Not used by the frontend |

The frontend calls only `/repository/analyze`, so the working user-facing path is
`predict.py`. However, `/ml/predict` is an exposed endpoint and would fail for every
request.

**Verdict:** integrating V6 K=5 requires a **new, versioned artifact bundle and a
single shared inference implementation**. The response contract can remain unchanged,
so **no breaking API or frontend contract change is required**. Cluster names/insights
and the Analytics page content must be refreshed.

### Confirmed bugs (must fix before V6 rollout)

| ID | Severity | Bug |
|---|---|---|
| B1 | High | `ml_service.py` never loads or applies `pca.pkl`; it passes 41 scaled features to a KMeans fitted on 27 PCs |
| B2 | High | `ml_service.py` encodes `["language","license"]` with a language-only encoder → `ValueError` |
| B3 | High | `ml_service.py` omits `branches` and `subscribers`; `engineer_features` → `KeyError: 'branches'` |
| B4 | High | `ml_service.py` hard-codes `contributors=0`, `releases=0`, `readme_size=0` |
| B5 | High | Two inference paths disagree; `/ml/predict` cannot succeed |
| B6 | High | Old artifacts (41→27→5) are dimensionally incompatible with V6 (30→18→5) |
| B7 | Medium | `cluster_analysis.py` joins clusters to raw rows by **row position**, not repository identity |
| B8 | Medium | `cluster_analysis.py` naming rules cannot express the V6 archetypes (Archived vs Dormant are conflated/ignored) |

### Confirmed V6 design gaps (mismatches, not "bugs" in current V0)

| ID | Gap |
|---|---|
| M1 | V6 requires log1p on 16 columns; production never log-transforms |
| M2 | V6 needs a 30-column ordered schema; production hard-codes 41 |
| M3 | V6 training reference is snapshot `2026-12-08`; live inference defaults to `2026-07-14` |
| M4 | V6 drops contributors/releases/branches, but shared `engineer_features` still requires them as inputs |
| M5 | KMeans label IDs are arbitrary; old `cluster_metadata.json` names do not apply to V6 |

---

## 2. Current production architecture

### 2.1 Component map

| Layer | File | Responsibility |
|---|---|---|
| API app | `server/app/main.py` | FastAPI app + CORS |
| Router | `server/app/api/router.py` | Mounts `/health`, `/ml`, `/repository` |
| Analyze endpoint | `server/app/api/routes/repository.py` | `POST /repository/analyze` → `ml.scripts.predict.predict` |
| Predict endpoint | `server/app/api/routes/ml.py` | `POST /ml/predict` → `app.services.ml_service` |
| GitHub client | `server/app/services/github.py` | Fetches repo object only (`/repos/{owner}/{repo}`) |
| ML service | `server/app/services/ml_service.py` | Second, inconsistent inference path |
| Subresource fetch | `server/ml/scripts/collect_data.py` | Contributors, releases, branches, README |
| Inference | `server/ml/scripts/predict.py` | Production inference used by the UI |
| Shared transform | `server/ml/utils/feature_transformer.py` | `engineer_features`, `drop_non_feature_columns`, `resolve_reference_timestamp` |
| Offline training | `server/ml/scripts/feature_engineering.py` | Language reduction, one-hot, scaler, PCA |
| Offline clustering | `server/ml/scripts/train_model.py` | KMeans, forced K=5 |
| Cluster labeling | `server/ml/scripts/cluster_analysis.py` | Naming + `cluster_metadata.json` |
| Artifacts | `server/ml/artifacts/` | scaler, encoder, PCA, KMeans, feature columns, metadata |
| Frontend | `client/src/services/api.ts` | Calls `/repository/analyze` |
| Frontend UI | `client/src/components/...` | Renders `profile`, `insight`, repo metrics |

### 2.2 Current production pipeline (offline training)

```
collect_data.py (legacy 250-repo dataset)
  └─ processed_dataset.csv (26 cols, no snapshot metadata)
        │
        ▼
feature_engineering.py
  1. reduce language → TOP8 + "Other"
  2. engineer_features(df, reference=2026-07-14)      # NO log1p
  3. OneHotEncoder(fit on df[["language"]])           # 9 columns
  4. drop identifiers / category / license / dates    # → 41 columns
  5. StandardScaler.fit_transform(41)                 # scaler.pkl
  6. PCA(n_components=0.95).fit_transform            # pca.pkl, 27 PCs
  7. save feature_columns.pkl (41, PRE-PCA names)
        │
        ▼
train_model.py
  X = feature_dataset.csv (27 PCA columns)
  KMeans(K=5, random_state=42, n_init=20)             # kmeans.pkl
        │
        ▼
cluster_analysis.py
  raw_df["cluster"] = cluster_df["cluster"]           # positional join
  name clusters by stars/releases thresholds
  save cluster_metadata.json
```

### 2.3 Current inference path A — `/repository/analyze` (frontend)

File: `server/ml/scripts/predict.py`, function `predict(owner, repo)`.

```
GitHub repo object + contributors/releases/branches/readme
  → extract_metadata()                        # 25+ columns incl. subscribers, topics
  → language reduce (TOP8 + Other)
  → engineer_features(df)                     # NO reference arg → 2026-07-14
  → ENCODER.transform(df[["language"]])       # 9 language one-hots
  → drop identifiers/category/license/dates
  → reindex(columns=FEATURE_COLUMNS, fill_value=0)   # 41 columns
  → SCALER.transform(41)
  → PCA.transform(41 → 27)
  → MODEL.predict(27)                         # KMeans
  → CLUSTER_METADATA[str(cluster)]            # old names/insights
  → {cluster, profile, insight}
```

This path is **structurally correct** (PCA is applied) and is the only path the
frontend uses. Its weaknesses are the stale fixed reference date and silent zero
fallback for failed subresource requests.

### 2.4 Current inference path B — `/ml/predict` (broken, unused by UI)

File: `server/app/services/ml_service.py`.

```
repo payload
  → prepare_features()
      contributors=0, releases=0, readme_size=0
      NO branches, NO subscribers
  → engineer_features(df)                     # KeyError: 'branches'
  → ENCODER.transform(df[["language","license"]])   # ValueError (encoder is language-only)
  → reorder to FEATURE_COLUMNS (41)
  → SCALER.transform(41)
  → MODEL.predict(41)                         # KMeans expects 27 → error
  (pca.pkl is never loaded)
```

The class does not load `pca.pkl` at all (`load_models`, lines 23–38) and never calls
`PCA.transform` (`predict_repository`, lines 111–120).

### 2.5 Serialized artifact inventory (current)

| Artifact | Type | Observed |
|---|---|---|
| `scaler.pkl` | `StandardScaler` | 41 input features |
| `encoder.pkl` | `OneHotEncoder` | 1 input (`language`), 9 categories: C, C++, Go, Java, JavaScript, Other, Python, Rust, TypeScript |
| `pca.pkl` | `PCA` | 41 inputs → 27 components, EVR sum **0.953052** |
| `kmeans.pkl` | `KMeans` | K=5, **27 inputs**, `random_state=42`, `n_init=20`, inertia 6592.4549 |
| `feature_columns.pkl` | list[str] | 41 PRE-PCA column names |
| `cluster_metadata.json` | dict | 5 clusters named by stars/releases thresholds |

Note: `feature_columns.pkl` stores **pre-PCA** names, which is correct for the scaler
input but easy to misread as the KMeans input. KMeans consumes the 27 PCA columns.

---

## 3. V6 K=5 specification (exact)

Source of truth: `server/ml/scripts/feature_experiments.py` (`VARIANTS`,
`build_variant_frame`, `fit_pca`) and
`server/ml/cluster_profiling_fresh/run_manifest.json`.

### 3.1 Variant definition

`V6_selected` = V5 (`CAPPED_RELATED` removed + log1p) plus:

- drop `RARE_LANGUAGE_COLUMNS = ["language_C", "language_C++", "language_Rust"]`
- drop `LOW_INFORMATION_COLUMNS = ["has_issues"]`

Dropped from the 41-feature V0 frame (11 total):

```
contributors, releases, branches,
stars_per_contributor, contributors_per_day, releases_per_year,
contributors_per_branch,
language_C, language_C++, language_Rust,
has_issues
```

### 3.2 Exact V6 input schema (30 columns, order matters)

```
 1 stars
 2 forks
 3 watchers
 4 subscribers
 5 open_issues
 6 size
 7 topics_count
 8 readme_size
 9 has_wiki
10 has_projects
11 has_pages
12 archived
13 disabled
14 repository_age_days
15 days_since_last_update
16 days_since_last_commit
17 fork_star_ratio
18 issues_per_star
19 documentation_score
20 stars_per_day
21 commit_recency_score
22 update_recency_score
23 watchers_per_star
24 subscribers_per_star
25 language_Go
26 language_Java
27 language_JavaScript
28 language_Other
29 language_Python
30 language_TypeScript
```

### 3.3 Log1p columns (16, applied before scaling)

```
stars, forks, watchers, subscribers, open_issues, size, topics_count,
readme_size, days_since_last_update, days_since_last_commit,
fork_star_ratio, issues_per_star, documentation_score, stars_per_day,
commit_recency_score, subscribers_per_star
```

The offline rule is dynamic (`skew > 1.0`, non-negative, >2 unique values). For
production, the resulting list **must be persisted** rather than recomputed on a
single row, because one row has no skew.

### 3.4 Fitted model dimensions (from fresh run)

| Stage | V6 | Current production |
|---|---|---|
| Pre-PCA feature count | **30** | 41 |
| Scaler input | **30** | 41 |
| PCA input → output | **30 → 18** | 41 → 27 |
| PCA cumulative EVR | **0.956426** | 0.953052 |
| KMeans input | **18** | 27 |
| KMeans K | 5 | 5 |
| KMeans `random_state` / `n_init` | 42 / 20 | 42 / 20 |
| Cluster sizes | **63/72/41/36/36** | 118/35/69/22/6 (stored labels) |
| Silhouette (K=5) | **0.1590** | 0.1334 (legacy) |

### 3.5 Observed K=5 label → archetype mapping (reference only)

From `server/ml/cluster_profiling_fresh/cluster_profiles.csv` for the seed-42 fit:

| KMeans label | Archetype | n |
|---|---|---|
| 2 | Large active flagship | 41 |
| 3 | Archived / retired | 36 |
| 0 | Dormant mid-size | 63 |
| 1 | Small / young active | 72 |
| 4 | Hobby / abandoned small | 36 |

**Do not hard-code this mapping.** KMeans label integers are arbitrary and can change
when the model is refit or a different seed/data snapshot is used. The mapping must
be derived at training time from centroid/profile statistics and persisted.

---

## 4. Production vs V6 compatibility matrix

| Dimension | Current production | V6 K=5 | Compatible? |
|---|---|---|---|
| Input feature names | 41 (V0) | 30 | **No** |
| Input feature order | V0 order | V6 order (§3.2) | **No** |
| Capped features | contributors/releases/branches retained | dropped | **No** |
| Rare language one-hots | C, C++, Rust retained | dropped | **No** |
| `has_issues` | retained | dropped | **No** |
| Log1p | none | 16 columns | **No** |
| Categorical encoding | language only, 9 categories | same 9 categories, 3 columns dropped | **Partial** (encoder reusable, output trimmed) |
| License encoding | not a model feature | not a model feature | **Yes** (but `ml_service` wrongly uses it) |
| Missing values | fresh: excluded; legacy: filled 0 | none allowed | **No** (must validate) |
| Scaler | fit on 41 | fit on 30 log-transformed | **No** |
| PCA | 41→27 | 30→18 | **No** |
| KMeans input dim | 27 | 18 | **No** |
| KMeans K | 5 | 5 | **Yes** |
| Cluster label semantics | star/release thresholds | archetypes incl. Archived/Dormant | **No** |
| Reference timestamp | fixed 2026-07-14 (legacy) | snapshot 2026-12-08 | **No** (policy needed) |
| Cluster→row join | row position | must be identity-keyed | **No** |

**Conclusion:** only K=5 and the language vocabulary carry over. Every numeric
transform artifact must be rebuilt.

---

## 5. Confirmed bugs, with evidence

### B1 (High) — KMeans receives scaled features, not PCA features

- File: `server/app/services/ml_service.py`
- `load_models` (lines 23–38) loads `kmeans`, `scaler`, `encoder`,
  `feature_columns` — **never `pca.pkl`**.
- `predict_repository` (lines 111–120):
  ```python
  scaled = self.scaler.transform(features)
  cluster = int(self.model.predict(scaled)[0])   # no PCA
  ```
- Evidence: loaded `kmeans.pkl` reports `n_features_in_ = 27`; `scaler.pkl` reports
  `n_features_in_ = 41`. The call would raise a feature-count error even if the
  earlier failures were bypassed.
- Impact: `/ml/predict` cannot return a valid cluster.

### B2 (High) — language+license encoded with a language-only encoder

- File: `server/app/services/ml_service.py`, `prepare_features` (lines 75–82):
  ```python
  encoded = self.encoder.transform(df[["language", "license"]])
  ```
- Evidence (reproduced): `ValueError: The feature names should match those that were
  passed during fit. Feature names unseen at fit time: - license`.
- `encoder.pkl` has `n_features_in_ = 1`, `feature_names_in_ = ['language']`.
- Impact: every `/ml/predict` request fails here (before B1).

### B3 (High) — missing `branches` and `subscribers` inputs

- File: `server/app/services/ml_service.py`, `prepare_features` (lines 42–69) builds a
  row without `branches` or `subscribers`.
- `ml/utils/feature_transformer.py`, `engineer_features` unconditionally evaluates
  `df["branches"]` (line 198) and `df["subscribers"]` (line 207).
- Evidence (reproduced): `KeyError: 'branches'`.
- Impact: `/ml/predict` fails even if B2 is fixed.

### B4 (High) — API-derived features hard-coded to zero

- File: `server/app/services/ml_service.py`, `prepare_features` lines 56–58:
  ```python
  "contributors": 0, "releases": 0, "readme_size": 0
  ```
- `accepted` repo fields such as `subscribers_count`, `topics` are never extracted.
- Impact: even if the request completed, `documentation_score`, `releases_per_year`,
  `contributors_per_day`, etc. would be fabricated zeros — silently wrong input.

### B5 (High) — two divergent inference implementations

- `/repository/analyze` → `ml/scripts/predict.py` (applies PCA, fetches subresources).
- `/ml/predict` → `app/services/ml_service.py` (broken, see B1–B4).
- The two paths load artifacts independently and have different feature construction.
- Impact: model behavior is endpoint-dependent; maintenance and rollback are unsafe.
- This matches prior finding **F7** in `server/ml/EVALUATION_AUDIT.md`.

### B6 (High) — old artifacts are dimensionally incompatible with V6

Verified from loaded artifacts and `run_manifest.json`:

| Artifact | Current | V6 needs |
|---|---|---|
| scaler inputs | 41 | 30 |
| PCA inputs → outputs | 41 → 27 | 30 → 18 |
| KMeans inputs | 27 | 18 |
| feature list | 41 V0 names | 30 V6 names |
| log1p config | absent | 16 columns |
- Impact: cannot reuse any fitted numeric artifact. Reusing them would either crash or
  silently compute meaningless distances.

### B7 (Medium) — positional cluster join

- File: `server/ml/scripts/cluster_analysis.py`, line 25:
  ```python
  raw_df["cluster"] = cluster_df["cluster"]
  ```
- `feature_dataset.csv` and `clustered_dataset.csv` carry **no `owner`/`repository`
  keys**; alignment depends on both files preserving row order.
- It happens to be aligned today, but any filtering, reordering, or regeneration
  silently mislabels repositories.
- This matches prior finding **F13**.

### B8 (Medium) — cluster naming cannot express V6 archetypes

- File: `server/ml/scripts/cluster_analysis.py`, lines 59–127.
- Rules use average stars/releases only; they never inspect `archived`, recency, or
  contributor/productivity structure.
- V6's five archetypes include **Archived** (100% archived) and **Dormant**
  (years-stale commits) as distinct segments. The old rules would not separate them.
- Impact: reusing `cluster_analysis.py` for V6 would produce misleading profile names.

---

## 6. Confirmed V6 mismatches / design gaps

### M1 — log1p is mandatory and absent

V6 training applies `np.log1p` to 16 skewed columns before scaling. Production
`feature_engineering.py` and `predict.py` never log-transform. Serving V6 without
log1p changes the distribution seen by the scaler/PCA and invalidates the model.

### M2 — explicit ordered schema is mandatory

The scaler and PCA were fit on a DataFrame whose column **order** is fixed (§3.2).
`predict.py` uses `reindex(columns=FEATURE_COLUMNS, fill_value=0)`, which preserves
the stored order, but `ml_service.py` uses a different assembly. A single ordered
schema artifact is required.

### M3 — reference timestamp mismatch

- V6 training (`processed_dataset_fresh.csv`) contains
  `snapshot_timestamp = 2026-12-08T08:54:37.934183+00:00`; `engineer_features` uses
  it via `resolve_reference_timestamp`.
- Live `/repository/analyze` calls `engineer_features(df)` with **no reference**.
  With no `snapshot_timestamp` column, `resolve_reference_timestamp` falls back to
  `DEFAULT_REFERENCE_TIMESTAMP = 2026-07-14 13:00:00 UTC`.
- Impact: age/recency features at inference would be computed relative to a date about
  **five months earlier** than the V6 training reference. That systematically changes
  `repository_age_days`, `days_since_last_update`, `days_since_last_commit`,
  `stars_per_day`, `update_recency_score`, `commit_recency_score`.

This is the single most important semantic mismatch after the numeric artifacts.

### M4 — V6 drops capped features, but the shared transformer still requires them

V6's **model matrix** excludes `contributors`, `releases`, `branches` and their
derived ratios. However, `engineer_features` computes all derived features
unconditionally, including:

```python
stars_per_contributor      # needs contributors
contributors_per_day       # needs contributors
releases_per_year          # needs releases
contributors_per_branch    # needs contributors + branches
```

Therefore, **as written**, V6 inference still needs contributor/release/branch inputs
even though those columns are later dropped. A V6-specific feature builder can avoid
the three subresource API calls entirely; reusing `engineer_features` cannot.

### M5 — cluster label mapping and metadata are invalid

`cluster_metadata.json` currently contains five star/release-based names
("Growing Community Projects", "Small & Experimental Projects", etc.). V6's segments
are different (flagship / archived / dormant / small-active / hobby). The metadata,
names, insights, and average statistics must be regenerated from the V6 model's own
training assignments.

---

## 7. Direct answers to the audit questions

| Question | Answer | Evidence |
|---|---|---|
| Does KMeans receive original features instead of PCA? | **Yes, in `ml_service.py`.** No, in `predict.py`. | B1; `predict.py` line 145; `ml_service` lines 114–116 |
| Does the API supply every required feature? | **`/ml/predict`: no** (missing branches, subscribers; zero placeholders). **`/repository/analyze`: yes**, via `collect_data`. | B3, B4; `extract_metadata` lines 705–747 |
| Are language/license encoders consistent? | **No.** The encoder is language-only; `ml_service` feeds language+license. Training and `predict.py` are consistent (language only). | B2; `encoder.feature_names_in_` |
| Are branches/subscribers/other GitHub fields missing? | **Yes in `ml_service`** (branches, subscribers). `predict.py` supplies them. `topics_count` depends on the GitHub payload including `topics`. | B3; `collect_data.extract_metadata` line 723 |
| Are cluster assignments joined by row position? | **Yes.** `cluster_analysis.py` line 25. | B7 |
| Are old production artifacts incompatible with V6? | **Yes, completely** (41→27→5 vs 30→18→5; no log1p; different schema). | B6; artifact introspection |

---

## 8. Potential risks (not confirmed as current failures)

| ID | Risk | Why it matters |
|---|---|---|
| R1 | Reference-time drift over months | V6 training is anchored at 2026-12-08. If inference uses `now`, recency features drift as time passes; if it pins the training date, features freeze and stop meaning "days since". A documented policy + periodic retraining is required. |
| R2 | Silent zero on subresource failure | `collect_data._legacy_count` returns 0 when contributors/releases/branches fail; `get_readme_size` returns 0 on failure. For V6, a failed README fetch becomes `readme_size=0` → `documentation_score=0`, an artificial value. |
| R3 | `topics` may be absent from the repo payload | `extract_metadata` uses `len(repo_data.get("topics", []))`. If the GitHub response omits `topics`, `topics_count=0`. `topics_count` is a retained V6 feature and a log1p column. |
| R4 | scikit-learn pickle drift | `pyproject.toml` allows `scikit-learn>=1.9.0`. Pickles are not guaranteed forward-compatible. Pin or validate at load. |
| R5 | Import-time artifact loading | `predict.py` loads all artifacts at module import; `ml_service = MLService()` instantiates at import. A bad/incompatible artifact can prevent the API from starting. |
| R6 | Blocking HTTP in async endpoint | `/repository/analyze` calls synchronous `predict()` (which performs `requests` calls) inside an `async def`. Under load this blocks the event loop. |
| R7 | Cluster IDs are not stable across retrains | Any stored/logged cluster integer can silently change meaning. Namespace by model version. |
| R8 | Windows console emoji output | `ml_service.py` prints emoji; a cp1252 console can raise `UnicodeEncodeError` before model logic. Prior finding F12. |
| R9 | V6 drops `has_issues`, `language_C/C++/Rust` | A C/C++/Rust repository maps to an all-zero language block after those columns are dropped. This is intentional (implicit "rare language"), but must be tested so it is not mistaken for a missing-encoding bug. |

---

## 9. Proposed V6 inference architecture

### 9.1 Design principles

1. **One inference implementation** shared by both endpoints.
2. **Immutable, versioned artifact bundle** containing every transform and its metadata.
3. **Explicit, ordered feature schema** reified as data, not code.
4. **Reference-timestamp policy** declared in the manifest and applied uniformly.
5. **Identity-keyed assignments** (`owner`/`repository`), never row position.
6. **No contract change** to existing response shapes.

### 9.2 Proposed pipeline

```
GitHub payload (repo + README; contributors/releases/branches optional)
        │
        ▼
[V6 feature builder]  (new; schema-driven)
  1. normalize language → TOP8 + "Other"
  2. compute only retained raw + engineered features
     (no contributors/releases/branches derivatives)
  3. assemble the exact 30-column order from model manifest
  4. log1p(16 persisted columns)
  5. validate: all 30 present, finite, correct dtype
        │
        ▼
scaler.transform(30)        # scaler_v6.pkl
        │
        ▼
pca.transform(30 → 18)      # pca_v6.pkl
        │
        ▼
kmeans.predict(18)          # kmeans_v6.pkl, K=5
        │
        ▼
label_mapping[label] → profile_key
        │
        ▼
cluster_profiles[profile_key] → {name, insight, stats}
        │
        ▼
{cluster, profile, insight}   (unchanged response shape)
```

### 9.3 Reference-timestamp policy (recommended)

- **Training:** use the dataset `snapshot_timestamp` (for the fresh dataset,
  `2026-12-08T08:54:37.934183+00:00`). Persist it in the manifest.
- **Inference:** compute `reference = pd.Timestamp.now(tz="UTC")` at request time so
  "days since" stays meaningful.
- **Manifest field:** `reference_time_policy: "inference_now_utc"` plus
  `training_reference_timestamp`.
- **Operations:** retrain on a rolling snapshot cadence and monitor the distribution
  of `days_since_last_commit` / `repository_age_days` for drift.
- **Do not** silently fall back to `DEFAULT_REFERENCE_TIMESTAMP` for V6 inference.

### 9.4 Required artifact bundle (must be trained/serialized together)

Create one atomic, versioned directory, e.g. `server/ml/artifacts/v6_k5_<timestamp>/`:

| Artifact | Content |
|---|---|
| `model_manifest.json` | `variant=V6_selected`, `k=5`, creation time, git commit, dataset path + SHA-256, snapshot timestamp, reference policy, library versions, feature order, log1p columns, language categories, training metrics |
| `feature_columns.json` | the exact 30 names in order (§3.2) |
| `log1p_columns.json` | the exact 16 names (§3.3) |
| `language_categories.json` | `["C","C++","Go","Java","JavaScript","Other","Python","Rust","TypeScript"]` |
| `encoder_v6.pkl` | `OneHotEncoder` fit on language only (or reuse/persist the category list and encode deterministically) |
| `scaler_v6.pkl` | `StandardScaler` fit on the **log1p-transformed** 30-column frame |
| `pca_v6.pkl` | `PCA(n_components=0.95, random_state=42)` → 18 components |
| `kmeans_v6.pkl` | `KMeans(K=5, random_state=42, n_init=20)` fit on 18 PCs |
| `label_mapping.json` | raw KMeans label → stable `profile_key`, derived at training time |
| `cluster_profiles.json` | per `profile_key`: display name, insight, size, medians/means of original features, dominant category |
| `training_assignments.csv` | `owner, repository, cluster_label, profile_key` (identity-keyed, for reproducibility/audit) |
| `training_metrics.json` | silhouette, Davies–Bouldin, Calinski–Harabasz, sizes, stability ARI |

Serialization rules:

- Write to a temporary directory and atomically rename on success.
- Refuse to activate a bundle whose internal dimensions disagree
  (`len(feature_columns) == scaler.n_features_in_`, `pca.n_features_in_ == len(feature_columns)`,
  `pca.n_components_ == kmeans.n_features_in_`, `kmeans.n_clusters == len(cluster_profiles)`).
- Never overwrite an existing version.

### 9.5 Label-mapping strategy

Do **not** assume V6 label `2` is "flagship" forever. At training time:

1. Fit KMeans and compute per-cluster original-feature medians.
2. Assign a deterministic `profile_key` using stable rules on the **training
   assignments**, e.g.:
   - `archived` if archived fraction ≥ 0.8
   - `hobby_stale` if median stars < 50 and median days-since-commit large
   - `flagship_active` if median stars and contributors highest
   - `dormant_mid` if median days-since-commit is very large but stars mid
   - `small_active` otherwise
3. Persist `label_mapping.json` and `cluster_profiles.json`.
4. The API returns the persisted `profile_key`/name, never the raw integer semantics.

The exact rule set must be reviewed once against the fresh profiles; it is a
training-time artifact, not runtime logic.

---

## 10. Required API changes

**No breaking contract changes are required.**

| Endpoint | Required change | Contract impact |
|---|---|---|
| `POST /repository/analyze` | Route through the new shared V6 inference service; return the same `{cluster, profile, insight, ...}` fields | None |
| `POST /ml/predict` | Fix by delegating to the same service (or explicitly deprecate). Keep `{cluster, repository, message}` | None if delegating |
| `GET /health` | Optionally add model-bundle readiness (additive) | Additive only |

Internal changes:

- `app/services/ml_service.py`: load and apply PCA; load the versioned bundle; stop
  encoding license; stop zero-filling API features; accept the full repo record.
- `app/api/routes/repository.py`: remove the direct dependency on
  `ml.scripts.predict` at import time if the new service is used; keep the response
  mapping unchanged.
- Consider moving the blocking inference off the event loop (`run_in_threadpool` or an
  async GitHub client) — performance, not contract.

Do **not** remove `repository.profile`/`repository.insight`; the frontend depends on
them.

---

## 11. Required frontend changes

**Required for correctness: none.** The UI consumes:

```ts
repository.profile, repository.insight,
repository.stars, repository.forks, repository.watchers,
repository.open_issues, repository.language, repository.size
```

All of these remain in the response.

**Recommended content updates (not code contracts):**

- `client/src/pages/Analytics.tsx` hard-codes "250 Repositories" and "PCA (95%)" and
  loads `/eda/elbow_plot.png`, `/eda/clusters_pca.png`. Update the copy/assets when
  the V6 model becomes production, otherwise the page describes the old model.
- Any marketing/README text describing cluster names or "best K" should use the new
  archetype names and the "fixed segmentation" framing.

**No change needed** to `client/src/services/api.ts` or the result components.

---

## 12. Backward compatibility

1. **Preserve the old artifacts.** Keep the current `server/ml/artifacts/*` untouched
   as the V0 bundle (or copy them into `artifacts/v0_legacy/`). Do not overwrite.
2. **Dual loader + active pointer.** Introduce a config value such as
   `OSRA_MODEL_BUNDLE`/`MODEL_VERSION` pointing at the active bundle. The loader reads
   `model_manifest.json`; switching is a pointer change, not a code change.
3. **Response stability.** Keep `cluster: int`, `profile: str`, `insight: str`, and all
   repository metric fields. Old clients continue to work.
4. **Cluster ID namespacing.** Log/store cluster IDs together with `model_version`.
   Do not compare V0 and V6 cluster integers.
5. **Graceful startup.** Validate the bundle at startup and fail closed with a clear
   error rather than serving an incompatible model.
6. **Feature-flag rollout.** Allow `MODEL_VERSION=v0_legacy` during the transition so
   the existing path remains available.
7. **Frozen offline evaluation is unaffected**; no datasets change.

---

## 13. Model versioning and rollback strategy

- **Immutable versioned bundles:**
  `ml/artifacts/v6_k5_20261210/`, `ml/artifacts/v0_legacy/`, etc.
- **Active pointer:** environment variable / config file selecting the bundle.
- **Manifest integrity:** record dataset SHA-256, snapshot timestamp, git commit,
  Python/pandas/numpy/scikit-learn versions, feature order, log1p columns, and fitted
  dimensions.
- **Startup guard:** verify dimension consistency and manifest presence; refuse to
  start on mismatch.
- **Rollback:** flip the pointer to `v0_legacy` and restart. Because the response
  contract is unchanged and the old bundle is untouched, rollback is immediate and
  requires no code change.
- **Retention:** keep the prior bundle and its training assignments for at least one
  release cycle.
- **Version in responses/logs (optional additive):** include `model_version` in logs
  and, if desired, as an additive response field after frontend tolerance is verified.

---

## 14. Integration steps in implementation order

> These are recommendations only; this audit does not implement them.

1. **Freeze and version the current V0 artifacts** into a legacy bundle. Confirm the
   current API still works (baseline).
2. **Fix the broken `/ml/predict` path first, independent of V6**, so both endpoints
   share one implementation:
   - load `pca.pkl`;
   - encode language only;
   - supply `branches` and `subscribers`;
   - stop zero-filling API-derived values (fetch or reject).
   Add regression tests.
3. **Create a schema-driven V6 feature builder** that:
   - accepts one normalized repository record;
   - computes only V6-retained features;
   - assembles the exact 30-column order;
   - applies the persisted 16 log1p columns;
   - validates finiteness and presence.
   Do not compute contributors/releases/branches derivatives.
4. **Define the reference-timestamp policy** and pass an explicit reference into the
   builder. For V6 inference, use `now(UTC)`; persist the training snapshot.
5. **Retrain V6 K=5 offline on the fresh dataset** using the existing
   `feature_experiments` methodology (`StandardScaler → PCA(0.95) → KMeans(n_init=20,
   random_state=42)`), and serialize the full bundle atomically (§9.4).
6. **Generate `label_mapping.json` and `cluster_profiles.json`** from the training
   assignments; verify the five profiles match the profiling report before shipping.
7. **Replace `cluster_analysis.py`'s positional join** with an identity-keyed join
   (`owner`, `repository`) and regenerate metadata from the V6 assignments.
8. **Rewrite `MLService` to load the versioned bundle** and use the shared builder +
   scaler + PCA + KMeans + label mapping. Route `/repository/analyze` and
   `/ml/predict` through it.
9. **Add startup validation** for the bundle manifest and dimensions.
10. **Update the Analytics page content/assets** and any documentation that states
    dataset size, feature count, PCA count, or cluster names.
11. **Run the acceptance tests in §15** in a staging environment.
12. **Roll out behind `MODEL_VERSION`**, compare V0 vs V6 outputs on a sample of live
    repositories, then switch the default.

---

## 15. Acceptance tests required before deployment

### 15.1 Offline reproduction

- [ ] Rebuilding the V6 feature frame from `processed_dataset_fresh.csv` with the
      production builder reproduces the 30 columns in §3.2 exactly (names and order).
- [ ] The reproduced log1p set equals the persisted 16 columns.
- [ ] `scaler.transform → pca.transform → kmeans.predict` on the training frame
      reproduces the saved seed-42 labels with `ARI = 1.0` and cluster sizes
      `63/72/41/36/36`.
- [ ] `silhouette = 0.1590`, `DB = 1.8640`, `CH = 43.45` (within numeric tolerance).

### 15.2 Artifact consistency

- [ ] `len(feature_columns) == 30 == scaler.n_features_in_`.
- [ ] `pca.n_features_in_ == 30` and `pca.n_components_ == 18`.
- [ ] `kmeans.n_features_in_ == 18` and `kmeans.n_clusters == 5`.
- [ ] `set(label_mapping) == set(range(5))` and every profile key is present in
      `cluster_profiles.json`.
- [ ] Manifest versions match the runtime environment (or a documented compatible
      range).
- [ ] Loading a deliberately corrupted/mismatched bundle fails closed.

### 15.3 Inference parity

- [ ] A single-repository inference through the shared service equals a direct
      `builder → scaler → pca → kmeans` computation for the same record.
- [ ] Both `/repository/analyze` and `/ml/predict` return the same cluster/profile for
      the same repository.
- [ ] `/repository/analyze` response still contains all fields consumed by
      `OverviewCards` and `RepositoryChart`.
- [ ] No `NaN`/`inf` reaches the scaler; missing required values produce a clear 4xx/5xx,
      not a silent zero.

### 15.4 Reference-time behavior

- [ ] The builder receives an explicit `reference`; it never falls back to
      `2026-07-14` for V6.
- [ ] With a fixed reference equal to the training snapshot, inference on a known
      training repository reproduces its training label.
- [ ] With `now(UTC)`, recency features are non-negative and monotonic relative to a
      later "now" (no future-timestamp negatives).

### 15.5 Schema and encoding edge cases

- [ ] Unknown language → `language_Other=1`; C/C++/Rust → all retained language
      one-hots zero (documented, not a bug).
- [ ] `language=None` → `Other`.
- [ ] Repository with `<2` distinct values in a log column still applies log1p, not a
      skewed recomputation.
- [ ] Missing `topics` → explicit `topics_count=0` policy documented and tested.
- [ ] Archived repository maps to the archived profile with high confidence.

### 15.6 Join and identity

- [ ] Cluster assignments are stored and joined by `(owner, repository)`.
- [ ] Shuffling the raw dataset does not change any repository's label.
- [ ] Duplicate `(owner, repository)` rows are rejected or deduplicated deterministically.

### 15.7 API/contract and operations

- [ ] OpenAPI schema for both endpoints is unchanged (no removed/renamed fields).
- [ ] Frontend `analyzeRepository` renders a result end-to-end against staging.
- [ ] `/health` (and any readiness check) confirms the active bundle.
- [ ] Rollback to `v0_legacy` restores the previous behavior with no code change.
- [ ] Existing `ml/tests` pass, plus new inference/bundle tests.
- [ ] Ruff is clean on changed files.

### 15.8 Live smoke tests

- [ ] Representative repositories from each V6 cluster (including `tensorflow/tensorflow`,
      an archived repo, a dormant repo, a small active repo, and a hobby repo) return
      the expected profile.
- [ ] Rate-limited/failed README fetch is handled (no silent `readme_size=0`).

---

## 16. Prioritized implementation plan

### P0 — Correctness blockers (must do before any V6 rollout)

1. **Unify inference.** Fix `ml_service.py` to use the same path as `predict.py`
   (load PCA, language-only encoding, supply branches/subscribers, no zero
   placeholders) or delete/delegate `/ml/predict`. (B1–B5)
2. **Build the V6 feature builder + persisted schema** (30 columns, 16 log1p columns)
   and the reference-timestamp policy. (M1–M4)
3. **Retrain and serialize the immutable V6 bundle** with manifest, scaler, PCA,
   KMeans, label mapping, profiles, and assignments. (B6, M5)
4. **Add startup bundle validation** and identity-keyed assignment storage/join.
   (B7, R4, R5)

### P1 — Safe rollout

5. **Regenerate cluster metadata/profiles** from V6 assignments; retire the old
   star-threshold naming for V6. (B8, M5)
6. **Route both endpoints through the shared service**; keep response contracts
   unchanged.
7. **Update Analytics page content/assets** and documentation.
8. **Implement `MODEL_VERSION` switch + rollback runbook.** (R7)
9. **Add integration tests** for parity, schema, edge cases, and rollback.

### P2 — Hardening / observability

10. Move blocking GitHub/inference work off the async event loop. (R6)
11. Pin or validate sklearn/numpy/pandas versions for pickle compatibility. (R4)
12. Add drift monitoring for time-derived features and recency distributions. (R1)
13. Harden subresource failure handling: distinguish "missing" from genuine zero.
    (R2)
14. Add additive `model_version` to logs (and optionally the response after frontend
    tolerance is verified). (R7)

---

## 17. Summary answers

- **Can V6 K=5 be integrated without changing the API contract?** Yes — the existing
  `{cluster, profile, insight, ...}` response can carry V6 results. Internal inference
  code and artifacts must change.
- **Can the current artifacts be reused?** No. All fitted numeric artifacts
  (scaler, PCA, KMeans) and the feature schema must be regenerated.
- **Is the current `/ml/predict` usable?** No. It fails on three independent issues and
  never applies PCA.
- **Is the main `/repository/analyze` path usable as a base?** Structurally yes; it
  applies PCA and supplies the full record. It must be extended with the V6 schema,
  log1p, reference policy, and versioned bundle.
- **What is the minimum safe change set?** One shared inference service + one
  immutable V6 bundle + identity-keyed assignments + startup validation + unchanged
  response shapes.
