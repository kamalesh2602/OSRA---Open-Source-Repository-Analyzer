"""Collect repository metadata from the GitHub REST API.

This module is a drop-in replacement for the original collector.  It keeps the
public helper functions used by ``ml/scripts/predict.py`` (``get_repository``,
``get_contributors``, ``get_releases``, ``get_branches``, ``get_readme_size``
and ``extract_metadata``) but adds:

* pagination for contributors, releases and branches (``per_page=100`` and
  ``Link: rel="next"``),
* explicit request status so a failed request is never silently written as a
  genuine zero count,
* retry/backoff for transient failures, secondary rate limits and 5xx errors,
* a per-run response cache to avoid duplicate calls for duplicate rows,
* collection metadata columns and a ``.meta.json`` sidecar.

The checked-in 250-repository dataset is never written unless
``overwrite=True`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

HEADERS = {
    "Accept": "application/vnd.github+json",
}

if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "raw" / "repositories.csv"

# The checked-in 250-repository dataset.  Kept for backwards compatibility but
# never used as the default output.
LEGACY_OUTPUT_FILE = BASE_DIR / "data" / "raw" / "repository_dataset.csv"

# Safe default for a fresh collection.
DEFAULT_OUTPUT_FILE = BASE_DIR / "data" / "raw" / "repository_dataset_fresh.csv"

# Backwards-compatible alias.  Points at the safe default, not the legacy file.
OUTPUT_FILE = DEFAULT_OUTPUT_FILE

# -----------------------------
# API configuration
# -----------------------------
API_ROOT = "https://api.github.com"

DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_BACKOFF_FACTOR = 1.0
DEFAULT_MAX_BACKOFF = 60.0
DEFAULT_MAX_RATE_LIMIT_WAIT = 60.0
DEFAULT_MAX_PAGES = 100
DEFAULT_PER_PAGE = 100
USER_AGENT = "OSRA-Collector/2.0"

# Values written to the ``*_status`` columns.
STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_FAILED = "failed"
STATUS_NOT_FOUND = "not_found"
STATUS_FORBIDDEN = "forbidden"
STATUS_RATE_LIMITED = "rate_limited"
STATUS_UNAUTHORIZED = "unauthorized"
STATUS_INCOMPLETE = "incomplete"

# A subresource counts as successfully collected when the request finished
# naturally (including a genuine empty result).
SUCCESS_STATUSES = {STATUS_OK, STATUS_EMPTY}

# Existing engineered features whose values change once the capped counts below
# are replaced with accurate paginated counts.  Documented here so the feature
# pipeline can be re-run deliberately instead of silently drifting.
FEATURES_AFFECTED_BY_ACCURATE_COUNTS = {
    "contributors": ["stars_per_contributor", "contributors_per_day"],
    "releases": ["releases_per_year"],
    "branches": ["contributors_per_branch"],
    "readme_size": ["documentation_score"],
}

_LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel="?next"?', re.IGNORECASE)


# -----------------------------
# Result types
# -----------------------------
@dataclass
class ApiResponse:
    """Normalised HTTP response used internally by :class:`GitHubClient`."""

    status_code: int | None
    headers: dict[str, str] = field(default_factory=dict)
    data: Any = None
    error: str | None = None
    url: str | None = None
    body: str | None = None


@dataclass
class PaginatedResult:
    """Outcome of a paginated list request."""

    items: list[Any] = field(default_factory=list)
    count: int | None = None
    status: str = STATUS_OK
    complete: bool = False
    pages: int = 0
    http_status: int | None = None
    error: str | None = None

    @property
    def partial_count(self) -> int:
        """Number of items fetched even when pagination did not finish."""
        return len(self.items)


@dataclass
class ObjectResult:
    """Outcome of a single-object request (repository, README, ...)."""

    data: Any = None
    size: int | None = None
    status: str = STATUS_OK
    complete: bool = False
    http_status: int | None = None
    error: str | None = None


# -----------------------------
# Low-level helpers
# -----------------------------
def parse_next_link(link_header: str | None) -> str | None:
    """Return the ``rel="next"`` URL from a GitHub ``Link`` header."""
    if not link_header:
        return None

    match = _LINK_NEXT_RE.search(link_header)
    if match:
        return match.group(1).strip()

    return None


def _get_header(headers: dict[str, str], name: str) -> str | None:
    """Case-insensitive header lookup for real and fake responses."""
    lowered = name.lower()
    for key, value in headers.items():
        if key.lower() == lowered:
            return value

    return None


def is_rate_limited(response: ApiResponse) -> bool:
    """Return True when a response represents a primary/secondary limit."""
    if response.status_code == 429:
        return True

    if response.status_code != 403:
        return False

    remaining = _get_header(response.headers, "X-RateLimit-Remaining")
    if remaining is not None and str(remaining).strip() == "0":
        return True

    if _get_header(response.headers, "Retry-After"):
        return True

    body = (response.body or "").lower()
    return "rate limit" in body or "secondary rate limit" in body


def classify_response(response: ApiResponse) -> str:
    """Map an HTTP response to a stable status string."""
    status_code = response.status_code

    if status_code is None:
        return STATUS_FAILED

    if status_code in (200, 204):
        return STATUS_OK

    if status_code == 404:
        return STATUS_NOT_FOUND

    if status_code == 401:
        return STATUS_UNAUTHORIZED

    if status_code in (403, 429):
        return STATUS_RATE_LIMITED if is_rate_limited(response) else STATUS_FORBIDDEN

    if status_code == 408 or 500 <= status_code < 600:
        return STATUS_FAILED

    return STATUS_FAILED


def _request_identity(url: str, params: dict[str, Any] | None) -> str:
    """Normalise a URL + params pair so equivalent requests compare equal.

    GitHub ``Link`` URLs embed the query string, while the first page passes
    the same query via ``params``.  Normalising both to a sorted query string
    lets the pagination loop guard detect a cycle before making a duplicate
    request.
    """
    split = urlsplit(url)
    query = dict(parse_qsl(split.query, keep_blank_values=True))

    if params:
        query.update({str(key): str(value) for key, value in params.items()})

    normalised_query = urlencode(sorted(query.items()))
    return urlunsplit(
        (split.scheme, split.netloc, split.path, normalised_query, split.fragment)
    )


# -----------------------------
# GitHub API client
# -----------------------------
class GitHubClient:
    """Small GitHub REST client with retries, rate-limit handling and caching."""

    def __init__(
        self,
        token: str | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        max_rate_limit_wait: float = DEFAULT_MAX_RATE_LIMIT_WAIT,
        max_pages: int = DEFAULT_MAX_PAGES,
        jitter: float = 0.1,
        cache: bool = True,
    ) -> None:
        resolved_token = token if token is not None else os.getenv("GITHUB_TOKEN")

        self.token = resolved_token
        self.session = session or requests.Session()
        self.sleep = sleep
        self.clock = clock
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.backoff_factor = max(0.0, backoff_factor)
        self.max_backoff = max(0.0, max_backoff)
        self.max_rate_limit_wait = max(0.0, max_rate_limit_wait)
        self.max_pages = max(1, max_pages)
        self.jitter = max(0.0, jitter)
        self.cache_enabled = cache
        self._cache: dict[str, ApiResponse] = {}

    # -- headers ---------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        }

        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        return headers

    # -- one HTTP attempt ------------------------------------------------
    def _request_once(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> ApiResponse:
        try:
            response = self.session.get(
                url,
                headers=self._headers(),
                params=params,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            return ApiResponse(status_code=None, error=str(exc), url=url)

        try:
            data = response.json()
        except ValueError:
            data = None

        body: str | None = None
        if response.status_code not in (200, 204):
            try:
                body = response.text
            except (requests.RequestException, UnicodeDecodeError):
                body = None

        return ApiResponse(
            status_code=response.status_code,
            headers=dict(response.headers or {}),
            data=data,
            error=None,
            url=str(getattr(response, "url", url)),
            body=body,
        )

    # -- retry/backoff ---------------------------------------------------
    def _backoff_delay(self, attempt: int) -> float:
        delay = min(
            self.backoff_factor * (2**attempt),
            self.max_backoff,
        )
        if self.jitter:
            delay += random.uniform(0, self.jitter)

        return delay

    def _retry_delay(self, response: ApiResponse, attempt: int) -> float | None:
        """Return seconds to wait before retrying, or None to stop."""
        status_code = response.status_code

        if status_code is None:
            # Network error.
            return self._backoff_delay(attempt)

        if is_rate_limited(response):
            retry_after = _get_header(response.headers, "Retry-After")
            if retry_after is not None:
                try:
                    wait = float(retry_after)
                except (TypeError, ValueError):
                    wait = 0.0
                return wait if wait <= self.max_rate_limit_wait else None

            reset = _get_header(response.headers, "X-RateLimit-Reset")
            if reset is not None:
                try:
                    wait = float(reset) - self.clock()
                except (TypeError, ValueError):
                    wait = 0.0

                if wait <= self.max_rate_limit_wait:
                    return max(wait, 0.0)

                return None

            return self._backoff_delay(attempt)

        if status_code == 408 or 500 <= status_code < 600:
            return self._backoff_delay(attempt)

        return None

    # -- public request --------------------------------------------------
    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> ApiResponse:
        """GET a URL, retrying transient failures and caching successes."""
        cache_key = _request_identity(url, params)

        if self.cache_enabled:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        response = ApiResponse(status_code=None, error="request not attempted")

        for attempt in range(self.max_retries + 1):
            response = self._request_once(url, params)

            if response.status_code in (200, 204):
                if self.cache_enabled:
                    self._cache[cache_key] = response

                return response

            if attempt >= self.max_retries:
                break

            delay = self._retry_delay(response, attempt)
            if delay is None:
                break

            self.sleep(delay)

        return response

    # -- pagination ------------------------------------------------------
    def get_paginated(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> PaginatedResult:
        """Fetch every page of a list endpoint using ``Link`` headers.

        A count is only reported when pagination finishes naturally.  If any
        page fails or the page guard is hit, ``count`` is ``None`` so callers
        cannot mistake a partial count for a genuine total.
        """
        items: list[Any] = []
        next_url: str | None = url
        next_params: dict[str, Any] | None = params
        seen: set[str] = set()
        pages = 0
        status = STATUS_OK
        complete = False
        http_status: int | None = None
        error: str | None = None

        while next_url is not None:
            request_key = _request_identity(next_url, next_params)
            if request_key in seen:
                status = STATUS_INCOMPLETE
                error = "pagination loop detected"
                break
            seen.add(request_key)

            response = self.get(next_url, next_params)
            http_status = response.status_code

            if response.status_code in (200, 204):
                pages += 1

                if response.status_code == 204:
                    complete = True
                    break

                data = response.data
                if data is None:
                    data = []

                if not isinstance(data, list):
                    status = STATUS_FAILED
                    error = "paginated endpoint returned a non-list payload"
                    break

                items.extend(data)

                next_url = parse_next_link(
                    _get_header(response.headers, "Link")
                )
                next_params = None

                if next_url is None:
                    complete = True
                    break

                if pages >= self.max_pages:
                    status = STATUS_INCOMPLETE
                    error = f"stopped after {pages} pages (max_pages={self.max_pages})"
                    break
            else:
                status = classify_response(response)
                error = response.error or (
                    f"HTTP {response.status_code}" if response.status_code else None
                )
                break

        if complete and status == STATUS_OK and not items:
            status = STATUS_EMPTY

        if not complete and status == STATUS_OK:
            status = STATUS_INCOMPLETE

        return PaginatedResult(
            items=items,
            count=len(items) if complete else None,
            status=status,
            complete=complete,
            pages=pages,
            http_status=http_status,
            error=error,
        )

    # -- single object ---------------------------------------------------
    def get_object(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> ObjectResult:
        response = self.get(url, params)
        status = classify_response(response)

        if status not in SUCCESS_STATUSES:
            return ObjectResult(
                status=status,
                complete=False,
                http_status=response.status_code,
                error=response.error
                or (
                    f"HTTP {response.status_code}"
                    if response.status_code
                    else None
                ),
            )

        if response.status_code == 204:
            return ObjectResult(
                status=STATUS_EMPTY,
                complete=True,
                http_status=response.status_code,
            )

        return ObjectResult(
            data=response.data,
            status=STATUS_OK,
            complete=True,
            http_status=response.status_code,
        )


# -----------------------------
# URLs and typed fetch helpers
# -----------------------------
def _repo_url(owner: str, repo: str) -> str:
    return f"{API_ROOT}/repos/{owner}/{repo}"


def _list_url(owner: str, repo: str, resource: str) -> str:
    return f"{API_ROOT}/repos/{owner}/{repo}/{resource}"


def fetch_contributors(client: GitHubClient, owner: str, repo: str) -> PaginatedResult:
    return client.get_paginated(
        _list_url(owner, repo, "contributors"),
        params={"per_page": DEFAULT_PER_PAGE},
    )


def fetch_releases(client: GitHubClient, owner: str, repo: str) -> PaginatedResult:
    return client.get_paginated(
        _list_url(owner, repo, "releases"),
        params={"per_page": DEFAULT_PER_PAGE},
    )


def fetch_branches(client: GitHubClient, owner: str, repo: str) -> PaginatedResult:
    return client.get_paginated(
        _list_url(owner, repo, "branches"),
        params={"per_page": DEFAULT_PER_PAGE},
    )


def fetch_readme(client: GitHubClient, owner: str, repo: str) -> ObjectResult:
    """Return README metadata.

    A 404 on this endpoint means the repository genuinely has no README, so it
    is reported as ``empty`` with size 0.  Auth/rate-limit/server failures are
    reported as failures with ``size=None``.
    """
    result = client.get_object(
        _list_url(owner, repo, "readme"),
        params=None,
    )

    if result.status == STATUS_NOT_FOUND:
        return ObjectResult(
            size=0,
            status=STATUS_EMPTY,
            complete=True,
            http_status=result.http_status,
        )

    if result.status not in SUCCESS_STATUSES:
        return result

    data = result.data if isinstance(result.data, dict) else {}
    size = data.get("size")

    try:
        size = int(size) if size is not None else 0
    except (TypeError, ValueError):
        size = 0

    return ObjectResult(
        data=result.data,
        size=size,
        status=result.status,
        complete=True,
        http_status=result.http_status,
    )


# -----------------------------
# Backwards-compatible helpers
# -----------------------------
_DEFAULT_CLIENT: GitHubClient | None = None


def get_default_client() -> GitHubClient:
    """Return the lazily-created module-level client."""
    global _DEFAULT_CLIENT

    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = GitHubClient()

    return _DEFAULT_CLIENT


def reset_default_client() -> None:
    """Reset the module-level client (useful for tests)."""
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = None


def github_get(url: str):
    """Legacy helper: return JSON on success, otherwise None."""
    result = get_default_client().get_object(url)

    if result.status == STATUS_OK:
        return result.data

    return None


def get_repository(owner: str, repo: str):
    result = get_default_client().get_object(_repo_url(owner, repo))

    if result.status != STATUS_OK or not isinstance(result.data, dict):
        print(f"Failed: {owner}/{repo} ({result.status})")
        return None

    return result.data


def _legacy_count(result: PaginatedResult) -> int:
    """Legacy helpers return an int; a failed request keeps the old 0 fallback.

    ``collect_data()`` does not use these helpers, so the dataset never records
    a failed request as a genuine zero.
    """
    return result.count if result.count is not None else 0


def get_contributors(owner: str, repo: str) -> int:
    return _legacy_count(fetch_contributors(get_default_client(), owner, repo))


def get_releases(owner: str, repo: str) -> int:
    return _legacy_count(fetch_releases(get_default_client(), owner, repo))


def get_branches(owner: str, repo: str) -> int:
    return _legacy_count(fetch_branches(get_default_client(), owner, repo))


def get_readme_size(owner: str, repo: str) -> int:
    result = fetch_readme(get_default_client(), owner, repo)

    return result.size if result.size is not None else 0


# -----------------------------
# Metadata extraction
# -----------------------------
def extract_metadata(
    repo_data,
    contributors,
    releases,
    branches,
    readme_size,
    category,
    *,
    snapshot_timestamp: str | None = None,
    collection_status: str | None = None,
    subresource_statuses: dict[str, str] | None = None,
    subresource_complete: dict[str, bool] | None = None,
    subresource_pages: dict[str, int] | None = None,
    collection_error: str | None = None,
):
    license_name = None

    if repo_data.get("license"):
        license_name = repo_data["license"]["spdx_id"]

    record = {
        # Repository
        "owner": repo_data["owner"]["login"],
        "repository": repo_data["name"],
        "category": category,

        # Popularity
        "stars": repo_data["stargazers_count"],
        "forks": repo_data["forks_count"],
        "watchers": repo_data["watchers_count"],
        "subscribers": repo_data["subscribers_count"],

        # Issues
        "open_issues": repo_data["open_issues_count"],

        # Repository Info
        "size": repo_data["size"],
        "language": repo_data["language"],
        "topics_count": len(repo_data.get("topics", [])),
        "license": license_name,
        "default_branch": repo_data["default_branch"],

        # Community
        "contributors": contributors,
        "releases": releases,
        "branches": branches,

        # Documentation
        "readme_size": readme_size,

        # Repository Flags
        "has_wiki": repo_data["has_wiki"],
        "has_projects": repo_data["has_projects"],
        "has_issues": repo_data["has_issues"],
        "has_pages": repo_data["has_pages"],
        "archived": repo_data["archived"],
        "disabled": repo_data["disabled"],

        # Dates
        "created_at": repo_data["created_at"],
        "updated_at": repo_data["updated_at"],
        "pushed_at": repo_data["pushed_at"],
    }

    # Collection metadata is only added when the collector provides it.  This
    # keeps predict.py's call signature and dataframe shape unchanged.
    if snapshot_timestamp is not None:
        record["snapshot_timestamp"] = snapshot_timestamp

    if collection_status is not None:
        record["collection_status"] = collection_status
        # Keep the column present for every collected row, even when the row is
        # complete.  pandas will write an empty cell for None.
        record["collection_error"] = collection_error

    if subresource_statuses is not None:
        for resource in ("contributors", "releases", "branches", "readme"):
            if resource in subresource_statuses:
                record[f"{resource}_status"] = subresource_statuses[resource]

    if subresource_complete is not None:
        for resource in ("contributors", "releases", "branches", "readme"):
            if resource in subresource_complete:
                record[f"{resource}_complete"] = bool(
                    subresource_complete[resource]
                )

    if subresource_pages is not None:
        for resource in ("contributors", "releases", "branches"):
            if resource in subresource_pages:
                record[f"{resource}_pages"] = subresource_pages[resource]

    return record


# -----------------------------
# Collection orchestration
# -----------------------------
def _guard_output(output_path: Path, overwrite: bool) -> None:
    resolved = output_path.resolve()

    if resolved == LEGACY_OUTPUT_FILE.resolve() and not overwrite:
        raise SystemExit(
            "Refusing to overwrite the checked-in 250-repository dataset at "
            f"{LEGACY_OUTPUT_FILE}.\n"
            "Choose a new --output path, or pass --overwrite explicitly."
        )

    if resolved.exists() and not overwrite:
        raise SystemExit(
            f"Output already exists: {resolved}\n"
            "Choose a new --output path, or pass --overwrite explicitly."
        )


def _atomic_write_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    df.to_csv(temporary, index=False)
    os.replace(temporary, output_path)


def _atomic_write_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output_path)


def _row_collection_status(statuses: dict[str, str]) -> str:
    if all(status in SUCCESS_STATUSES for status in statuses.values()):
        return "complete"

    return "partial"


def collect_data(
    input_file: str | Path | None = None,
    output_file: str | Path | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    client: GitHubClient | None = None,
    show_progress: bool = True,
    write_sidecar: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collect a fresh dataset without touching the checked-in snapshot.

    Returns ``(dataframe, metadata)``.  ``metadata`` is also written next to the
    CSV as ``<output-stem>.meta.json``.
    """
    input_path = Path(input_file) if input_file is not None else INPUT_FILE
    output_path = (
        Path(output_file) if output_file is not None else DEFAULT_OUTPUT_FILE
    )

    _guard_output(output_path, overwrite)

    repositories = pd.read_csv(input_path)

    if limit is not None:
        repositories = repositories.head(limit)

    snapshot_timestamp = datetime.now(UTC).isoformat()
    client = client or GitHubClient()

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    status_counter: Counter[str] = Counter()
    error_counter: Counter[str] = Counter()

    iterator: Iterable = repositories.iterrows()

    if show_progress:
        iterator = tqdm(
            iterator,
            total=len(repositories),
            desc="Collecting repositories",
        )

    for _, row in iterator:
        owner = row["owner"]
        repo = row["repository"]
        category = row["category"]

        repository = client.get_object(_repo_url(owner, repo))

        if repository.status != STATUS_OK or not isinstance(
            repository.data, dict
        ):
            failures.append(
                {
                    "owner": owner,
                    "repository": repo,
                    "category": category,
                    "status": repository.status,
                    "http_status": repository.http_status,
                    "error": repository.error,
                }
            )
            status_counter[repository.status] += 1
            if repository.error:
                error_counter[repository.error] += 1
            continue

        contributors = fetch_contributors(client, owner, repo)
        releases = fetch_releases(client, owner, repo)
        branches = fetch_branches(client, owner, repo)
        readme = fetch_readme(client, owner, repo)

        statuses = {
            "contributors": contributors.status,
            "releases": releases.status,
            "branches": branches.status,
            "readme": readme.status,
        }
        complete = {
            "contributors": contributors.complete,
            "releases": releases.complete,
            "branches": branches.complete,
            "readme": readme.complete,
        }
        pages = {
            "contributors": contributors.pages,
            "releases": releases.pages,
            "branches": branches.pages,
        }

        for status in statuses.values():
            status_counter[status] += 1

        errors = [
            f"{name}: {result.error}"
            for name, result in (
                ("contributors", contributors),
                ("releases", releases),
                ("branches", branches),
                ("readme", readme),
            )
            if result.error
        ]

        for error in errors:
            error_counter[error] += 1

        rows.append(
            extract_metadata(
                repository.data,
                contributors.count,
                releases.count,
                branches.count,
                readme.size,
                category,
                snapshot_timestamp=snapshot_timestamp,
                collection_status=_row_collection_status(statuses),
                subresource_statuses=statuses,
                subresource_complete=complete,
                subresource_pages=pages,
                collection_error="; ".join(errors) if errors else None,
            )
        )

    df = pd.DataFrame(rows)
    _atomic_write_csv(df, output_path)

    metadata = {
        "collector_version": "2.0",
        "snapshot_timestamp": snapshot_timestamp,
        "input_file": str(input_path),
        "output_file": str(output_path),
        "requested_repositories": len(repositories),
        "collected_repositories": len(df),
        "failed_repositories": failures,
        "collection_status_counts": dict(sorted(status_counter.items())),
        "collection_error_counts": dict(sorted(error_counter.items())),
        "rows_by_collection_status": (
            df["collection_status"].value_counts().to_dict()
            if "collection_status" in df.columns
            else {}
        ),
        "subresource_status_counts": {
            resource: {
                key: int(value)
                for key, value in df[f"{resource}_status"]
                .value_counts()
                .items()
            }
            for resource in ("contributors", "releases", "branches", "readme")
            if f"{resource}_status" in df.columns
        },
        "config": {
            "per_page": DEFAULT_PER_PAGE,
            "max_pages": client.max_pages,
            "max_retries": client.max_retries,
            "timeout_seconds": client.timeout,
            "authenticated": bool(client.token),
        },
        "features_affected_by_accurate_counts": (
            FEATURES_AFFECTED_BY_ACCURATE_COUNTS
        ),
        "count_semantics": (
            "contributors/releases/branches/readme_size are written as empty "
            "(NaN) when the request did not complete; a numeric 0 means a "
            "genuine empty result."
        ),
    }

    if write_sidecar:
        metadata_path = output_path.with_suffix(".meta.json")
        _atomic_write_json(metadata, metadata_path)

    print("\nCollection summary")
    print("-" * 50)
    print(f"Requested repositories : {len(repositories)}")
    print(f"Collected repositories : {len(df)}")
    print(f"Failed repositories    : {len(failures)}")
    print(f"Dataset saved to       : {output_path}")
    if write_sidecar:
        print(f"Metadata saved to      : {output_path.with_suffix('.meta.json')}")

    if status_counter:
        print("\nSubresource status counts:")
        for status, count in sorted(status_counter.items()):
            print(f"  {status:<12} {count}")

    return df, metadata


# -----------------------------
# CLI
# -----------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect GitHub repository metadata with pagination, retries and "
            "collection-status metadata."
        )
    )
    parser.add_argument(
        "--input",
        default=str(INPUT_FILE),
        help="CSV of owner/repository/category rows (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Destination CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only collect the first N rows (useful for smoke tests).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=DEFAULT_MAX_PAGES,
        help="Per-subresource pagination guard (default: %(default)s).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="Retries per request (default: %(default)s).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="HTTP timeout in seconds (default: %(default)s).",
    )
    parser.add_argument(
        "--max-rate-limit-wait",
        type=float,
        default=DEFAULT_MAX_RATE_LIMIT_WAIT,
        help=(
            "Maximum seconds to wait for a rate-limit reset; longer waits "
            "return a rate_limited status (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing over an existing output file.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress bar.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    client = GitHubClient(
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_pages=args.max_pages,
        max_rate_limit_wait=args.max_rate_limit_wait,
    )

    collect_data(
        input_file=args.input,
        output_file=args.output,
        limit=args.limit,
        overwrite=args.overwrite,
        client=client,
        show_progress=not args.no_progress,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
