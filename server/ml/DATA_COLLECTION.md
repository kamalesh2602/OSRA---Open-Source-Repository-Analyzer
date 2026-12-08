# GitHub Collection Pipeline Upgrade

This document describes the data-collection fixes for
`server/ml/scripts/collect_data.py`.  It does not change the production model,
training scripts, API endpoints, or frontend.

## 1. What changed

The original collector made one request per subresource with GitHub's default
page size (30) and wrote `0` whenever a request failed.  The new collector:

- requests `per_page=100` and follows `Link: rel="next"` for contributors,
  releases and branches;
- records a status for every subresource request;
- writes `NaN` (empty CSV cell) instead of `0` when a request did not complete;
- retries transient failures, 5xx responses and rate limits with backoff;
- caches successful responses for the duration of a run;
- writes collection metadata columns and a `.meta.json` sidecar;
- refuses to overwrite the checked-in 250-repository dataset by default.

The original 26 data columns are unchanged.  Collection columns are appended.

## 2. Pagination

`GitHubClient.get_paginated()`:

1. Calls the endpoint with `per_page=100`.
2. Reads `Link` from the response headers and extracts the `rel="next"` URL.
3. Keeps requesting until there is no `next` link (natural termination).
4. Treats HTTP `204 No Content` as a genuine empty result.
5. Stops and marks the result `incomplete` if:
   - the `max_pages` guard is reached (default 100 pages = 10,000 items), or
   - the same normalised URL is requested twice (`pagination loop detected`).
6. Returns `count=None` whenever pagination did not finish naturally.
   `partial_count` is available for diagnostics, but it is never written as a
   total.

Applied to:

- `GET /repos/{owner}/{repo}/contributors`
- `GET /repos/{owner}/{repo}/releases`
- `GET /repos/{owner}/{repo}/branches`

The README endpoint returns a single object, so it is not paginated.  A `404`
there means the repository genuinely has no README and is recorded as
`readme_size=0` with status `empty`.

## 3. Status semantics

Each of `contributors`, `releases`, `branches` and `readme` gets a status
column and a completeness flag.

| Status | Meaning | Count written |
|---|---|---|
| `ok` | Request(s) succeeded and produced at least one item | numeric |
| `empty` | Request(s) succeeded with zero items (or no README) | `0` |
| `not_found` | Endpoint or repository returned 404 | empty (`NaN`) |
| `forbidden` | 403 without rate-limit indicators | empty (`NaN`) |
| `rate_limited` | 403/429 rate limit, including secondary limits | empty (`NaN`) |
| `unauthorized` | 401 (missing/invalid token) | empty (`NaN`) |
| `failed` | Network error or 5xx after retries | empty (`NaN`) |
| `incomplete` | Page guard or pagination loop stopped the walk | empty (`NaN`) |

A numeric `0` therefore always means a genuine zero, never a failed request.
For a partial page walk, only `partial_count` (in memory) holds the number of
items seen; the CSV count stays empty.

## 4. New columns

Appended to the existing schema:

| Column | Meaning |
|---|---|
| `snapshot_timestamp` | UTC ISO-8601 time for the collection run |
| `collection_status` | `complete` or `partial` for that row |
| `collection_error` | Semicolon-separated subresource errors, or empty |
| `contributors_status` | Status for the contributors request |
| `releases_status` | Status for the releases request |
| `branches_status` | Status for the branches request |
| `readme_status` | Status for the README request |
| `contributors_complete` | `True` when the page walk finished naturally |
| `releases_complete` | Same for releases |
| `branches_complete` | Same for branches |
| `readme_complete` | Same for README |
| `contributors_pages` | Pages fetched from the contributors endpoint |
| `releases_pages` | Pages fetched from the releases endpoint |
| `branches_pages` | Pages fetched from the branches endpoint |

A row is `complete` only when all four subresources are `ok` or `empty`.
Repository-level failures (for example a 404 on `/repos/{owner}/{repo}`) are not
written as partially-filled rows; they are listed in the sidecar
`failed_repositories` array.

## 5. Retry and rate-limit handling

`GitHubClient` retries:

- network exceptions (`requests.RequestException`),
- HTTP 408 and 5xx,
- HTTP 403/429 identified as rate limits.

Backoff is exponential (`backoff_factor * 2**attempt`), capped by
`max_backoff`, with a small jitter.  When GitHub supplies `Retry-After`, that
delay is used.  When only `X-RateLimit-Reset` is supplied, the client waits
until the reset if the wait is within `max_rate_limit_wait` (default 60s);
otherwise it stops and records `rate_limited` rather than blocking for an hour.

`403` responses without rate-limit indicators are treated as `forbidden` and
are not retried.  Authentication is unchanged: `GITHUB_TOKEN` from `.env` or
the environment is sent as `Authorization: Bearer <token>`.  No token is
written to the dataset or sidecar (`authenticated` is only a boolean).

Successful responses are cached by normalised URL for one client instance.
This avoids duplicate calls when the input contains the same repository twice
and prevents a pagination link from re-fetching an earlier page.

## 6. Output safety

| Path | Role |
|---|---|
| `ml/data/raw/repositories.csv` | Input list of owner/repository/category |
| `ml/data/raw/repository_dataset.csv` | Checked-in 250-repository snapshot; never written by default |
| `ml/data/raw/repository_dataset_fresh.csv` | Default output for new runs |
| `ml/data/raw/repository_dataset_fresh.meta.json` | Sidecar metadata for the run |

`collect_data()` refuses to write an existing file unless `overwrite=True` is
passed.  It also refuses the legacy path explicitly, even with `overwrite`, to
avoid replacing the checked-in snapshot accidentally.  Writes are atomic
(`.tmp` file then `os.replace`).

The sidecar records:

- collector version and snapshot timestamp;
- input/output paths;
- requested and collected row counts;
- repository-level failures with status, HTTP code and error;
- status counts per subresource and per row;
- retry/page/auth configuration;
- the feature list affected by accurate counts;
- the count semantics described above.

## 7. Existing features affected by accurate counts

Once pagination returns true counts, these engineered features change:

| Accurate field | Affected engineered features |
|---|---|
| `contributors` | `stars_per_contributor`, `contributors_per_day` |
| `releases` | `releases_per_year` |
| `branches` | `contributors_per_branch` |
| `readme_size` | `documentation_score` |

The collector also identifies the affected list in
`FEATURES_AFFECTED_BY_ACCURATE_COUNTS` and in the sidecar.  It does **not**
re-run feature engineering or retrain anything.

## 8. Compatibility and migration notes

- The original 26 data columns keep their names, order, and types.
- `collect_data.py` writes `repository_dataset_fresh.csv`, so the next pipeline
  step must be pointed at the new file explicitly.
- `preprocess.py` detects the input format automatically:
  - **Legacy** (no collection metadata): keeps the historical `fillna(0)`
    behaviour.  Legacy zeros may include failed requests and are semantically
    different from fresh-collector zeros.
  - **Fresh** (has `collection_status` / `*_status` / `*_complete` /
    `snapshot_timestamp`): applies the status-aware missing-data policy below.
    A failed, forbidden, unauthorized, rate-limited or incomplete request is
    written as `NaN`, never as `0`.
- `predict.py` still imports the legacy helpers
  (`get_contributors`, `get_releases`, `get_branches`, `get_readme_size`,
  `extract_metadata`).  Those helpers keep their old integer return type, so
  prediction behavior is unchanged.  On failure they still return `0`; the
  dataset collector does not use them.
- `extract_metadata()` adds collection columns only when the collector passes
  the new keyword arguments, so prediction rows keep their old shape.

## 8.1 Status-aware preprocessing

Run from `server/`:

```powershell
python -m ml.scripts.preprocess `
  --input ml/data/raw/repository_dataset_fresh.csv `
  --output ml/data/processed/processed_dataset_fresh.csv
```

Options:

```text
--input PATH                 raw dataset CSV
--output PATH                processed destination CSV
--overwrite                  allow replacing an existing output file
--incomplete-policy exclude  drop rows with failed/incomplete API features (default)
--incomplete-policy keep     retain those rows with NaN API-derived fields
```

Safety:

- an existing output is never replaced unless `--overwrite` is passed;
- `ml/data/raw/repository_dataset.csv` is always refused as an output path;
- writes are atomic (`.tmp` then replace);
- `snapshot_timestamp` and all collection status columns are preserved in the
  processed CSV for auditability.

### Missing-data policy

| API-derived feature | Source subresource | Valid when | Otherwise |
|---|---|---|---|
| `contributors` | `contributors_status` + `contributors_complete` | `ok`/`empty` and complete | `NaN` |
| `releases` | `releases_status` + `releases_complete` | `ok`/`empty` and complete | `NaN` |
| `branches` | `branches_status` + `branches_complete` | `ok`/`empty` and complete | `NaN` |
| `readme_size` | `readme_status` + `readme_complete` | `ok`/`empty` and complete | `NaN` |

A numeric `0` is preserved only when the collector explicitly reported a
genuine empty result.  Language and license keep their historical textual
defaults (`Unknown`, `No License`); they are repository metadata, not API
subresources.

**Incomplete rows:** the default `exclude` policy drops rows whose collection
is not complete or whose API-derived features cannot be trusted.  This keeps
the feature matrix free of synthetic values.  `keep` is available for
inspection; derived ratios then stay `NaN` and
`feature_engineering.py` refuses to scale a matrix containing missing values.

### Feature-engineering semantics

- Collection status, completeness, page-count and snapshot columns never enter
  the ML feature matrix.
- Time-dependent features use `snapshot_timestamp` as a fixed reference.  If a
  legacy processed dataset has no snapshot, they use the fixed anchor
  `2026-07-14T13:00:00+00:00` (the same anchor as the feature experiments).
- A derived ratio that depends on a missing API-derived value remains `NaN`;
  it is never silently converted to zero.

## 9. Commands

Run from `server/`.

Collect a fresh dataset (writes a new file, never the checked-in snapshot):

```powershell
python -m ml.scripts.collect_data --output ml/data/raw/repository_dataset_fresh.csv
```

With `uv`:

```powershell
uv run python -m ml.scripts.collect_data --output ml/data/raw/repository_dataset_fresh.csv
```

Small live smoke test (5 repositories):

```powershell
python -m ml.scripts.collect_data --limit 5 --output ml/data/raw/repository_dataset_smoke.csv
```

Preprocess a collected dataset without overwriting an existing processed file:

```powershell
python -m ml.scripts.preprocess `
  --input ml/data/raw/repository_dataset_fresh.csv `
  --output ml/data/processed/processed_dataset_fresh.csv
```

Useful options:

```text
--input PATH                 owner/repository/category CSV
--output PATH                destination CSV
--limit N                    first N input rows only
--max-pages N                per-subresource pagination guard
--max-retries N              retries per request
--timeout SECONDS            HTTP timeout
--max-rate-limit-wait SEC    cap on rate-limit reset waiting
--overwrite                  allow replacing an existing output file
--no-progress                disable tqdm
```

## 10. Tests

The tests use a fake `requests.Session`; they never call GitHub.  Preprocessing
and feature-engineering tests use synthetic in-memory dataframes.

```powershell
python -m pytest ml/tests/test_collect_data.py ml/tests/test_preprocess.py -v
```

Coverage includes:

- multi-page `Link` traversal and natural termination;
- genuine empty results (HTTP 200 `[]` and 204);
- a failed first page and a failed later page;
- `max_pages` truncation and pagination loops;
- transient 5xx/network retries and rate-limit retries;
- rate limits that exceed the wait budget;
- `403 forbidden` vs `403 rate_limited`;
- README 404 vs README failure;
- response caching;
- metadata column shape and backward compatibility;
- end-to-end collection with a partial row and a repository failure;
- refusal to overwrite the legacy dataset or any existing output;
- genuine zero vs failed/forbidden/unauthorized/rate-limited/incomplete
  API-derived features during preprocessing;
- complete vs partial collection rows and both incomplete-row policies;
- derived ratios staying `NaN` when their source value is missing;
- snapshot timestamp handling and the fixed legacy reference anchor;
- collection metadata being excluded from the ML feature matrix;
- explicit preprocessing input/output paths and overwrite protection;
- legacy `fillna(0)` behaviour remaining available for old datasets.

## 11. Remaining limitations

- Pagination uses the REST list endpoints.  GitHub's contributors endpoint does
  not include anonymous contributors unless `anon=1` is requested; this
  collector keeps the historical non-anonymous behavior.
- Extremely large repositories may exceed the default 100-page guard.  They are
  marked `incomplete` and their counts are left empty rather than truncated.
- `max_rate_limit_wait` defaults to 60s.  A primary rate limit that resets much
  later stops with `rate_limited`; re-run after the reset or raise the budget.
- Repository-level failures are skipped from the CSV and recorded only in the
  sidecar.  Downstream code must decide whether to retry those repositories.
- The collector cannot distinguish a genuine `404` for an endpoint that is
  disabled from a repository-level permission issue; both are recorded as
  `not_found` for that subresource.
- The default `exclude` preprocessing policy removes incomplete rows rather
  than imputing them.  This is safe but can reduce the training set size after
  a partial GitHub outage.
- Legacy datasets without collection metadata still use `fillna(0)` for
  backward compatibility.  Their zeros cannot be proven to be genuine, so
  legacy and fresh feature semantics should not be mixed without recording the
  source dataset.
- The fixed feature-engineering reference timestamp is the collection snapshot
  for fresh data and the `2026-07-14T13:00:00+00:00` reconstruction anchor for
  legacy data.  Re-running feature engineering against a different snapshot
  will legitimately shift age/recency features.
- `engineer_features()` no longer reads wall-clock time.  Callers that need
  live wall-clock recency (for example an interactive prediction row without
  snapshot metadata) should pass an explicit current `reference_timestamp`;
  otherwise the fixed anchor is used.  Dataset training therefore stays
  reproducible, but live prediction recency semantics changed.
- No live GitHub collection was performed as part of this preprocessing work.
  The checked-in `repository_dataset_fresh.csv` still reflects the failed
  401/unauthorized collection attempt and is not suitable for training.
