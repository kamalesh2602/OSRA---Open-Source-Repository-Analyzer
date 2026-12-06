"""Tests for the GitHub collector using mocked API responses.

No network access is performed.  Each test drives ``GitHubClient`` with a
``FakeSession`` whose routes return small, deterministic payloads.
"""

from __future__ import annotations

import json
from urllib.parse import urlencode

import pandas as pd
import pytest
import requests

import ml.scripts.collect_data as collector
from ml.scripts.collect_data import (
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_FORBIDDEN,
    STATUS_INCOMPLETE,
    STATUS_NOT_FOUND,
    STATUS_OK,
    STATUS_RATE_LIMITED,
    GitHubClient,
    build_parser,
    extract_metadata,
    fetch_readme,
)

BASE = "https://api.github.com/repos/acme/widget"
CONTRIBUTORS = f"{BASE}/contributors"
RELEASES = f"{BASE}/releases"
BRANCHES = f"{BASE}/branches"
README = f"{BASE}/readme"


# ---------------------------------------------------------------------------
# Fake HTTP plumbing
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        data=None,
        headers: dict | None = None,
        text: str = "",
        url: str | None = None,
        invalid_json: bool = False,
    ) -> None:
        self.status_code = status_code
        self._data = data
        self.headers = headers or {}
        self.text = text
        self.url = url
        self._invalid_json = invalid_json

    def json(self):
        if self._invalid_json:
            raise ValueError("not json")

        return self._data


def _key(url: str, params: dict | None = None) -> str:
    if not params:
        return url

    query = urlencode(sorted((str(key), str(value)) for key, value in params.items()))
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}{query}"


class FakeSession:
    """Minimal ``requests.Session`` stand-in keyed by URL + query."""

    def __init__(self) -> None:
        self.routes: dict[str, object] = {}
        self.calls: list[str] = []

    def add(self, url: str, response, params: dict | None = None) -> None:
        self.routes[_key(url, params)] = response

    def get(self, url, headers=None, params=None, timeout=None):
        key = _key(url, params)
        self.calls.append(key)

        if key not in self.routes:
            raise AssertionError(f"Unexpected request: {key}")

        route = self.routes[key]

        if isinstance(route, list):
            route = route.pop(0) if len(route) > 1 else route[0]

        if isinstance(route, BaseException):
            raise route

        return route


def make_client(session: FakeSession, **kwargs) -> GitHubClient:
    kwargs.setdefault("max_retries", 2)
    kwargs.setdefault("backoff_factor", 0.0)
    kwargs.setdefault("jitter", 0.0)
    kwargs.setdefault("max_rate_limit_wait", 0.0)

    return GitHubClient(
        token="test-token",
        session=session,
        sleep=lambda _seconds: None,
        **kwargs,
    )


def repo_payload(name: str) -> dict:
    return {
        "owner": {"login": "acme"},
        "name": name,
        "license": {"spdx_id": "MIT"},
        "stargazers_count": 10,
        "forks_count": 2,
        "watchers_count": 10,
        "subscribers_count": 3,
        "open_issues_count": 1,
        "size": 100,
        "language": "Python",
        "topics": ["one", "two"],
        "default_branch": "main",
        "has_wiki": True,
        "has_projects": False,
        "has_issues": True,
        "has_pages": False,
        "archived": False,
        "disabled": False,
        "created_at": "2020-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "pushed_at": "2026-01-01T00:00:00Z",
    }


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------
def test_pagination_follows_link_header():
    session = FakeSession()
    page_two = f"{CONTRIBUTORS}?per_page=100&page=2"
    session.add(
        CONTRIBUTORS,
        FakeResponse(
            200,
            [{"login": "a"}, {"login": "b"}],
            {
                "Link": (
                    f'<{page_two}>; rel="next", '
                    f'<{page_two}>; rel="last"'
                )
            },
        ),
        params={"per_page": 100},
    )
    session.add(page_two, FakeResponse(200, [{"login": "c"}]))

    result = make_client(session).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count == 3
    assert result.partial_count == 3
    assert result.status == STATUS_OK
    assert result.complete is True
    assert result.pages == 2
    assert session.calls == [
        _key(CONTRIBUTORS, {"per_page": 100}),
        page_two,
    ]


def test_pagination_empty_result_is_genuine_zero():
    session = FakeSession()
    session.add(CONTRIBUTORS, FakeResponse(200, []), params={"per_page": 100})

    result = make_client(session).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count == 0
    assert result.status == STATUS_EMPTY
    assert result.complete is True
    assert result.pages == 1


def test_pagination_204_is_genuine_zero():
    session = FakeSession()
    session.add(CONTRIBUTORS, FakeResponse(204, None), params={"per_page": 100})

    result = make_client(session).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count == 0
    assert result.status == STATUS_EMPTY
    assert result.complete is True


def test_pagination_failure_returns_no_count():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        FakeResponse(500, None, text="boom"),
        params={"per_page": 100},
    )

    client = make_client(session, max_retries=2)
    result = client.get_paginated(CONTRIBUTORS, params={"per_page": 100})

    assert result.count is None
    assert result.partial_count == 0
    assert result.status == STATUS_FAILED
    assert result.complete is False
    assert result.http_status == 500
    assert len(session.calls) == 3  # initial attempt + 2 retries


def test_partial_page_failure_is_incomplete():
    session = FakeSession()
    page_two = f"{CONTRIBUTORS}?per_page=100&page=2"
    session.add(
        CONTRIBUTORS,
        FakeResponse(
            200,
            [{"login": "a"}, {"login": "b"}],
            {"Link": f'<{page_two}>; rel="next"'},
        ),
        params={"per_page": 100},
    )
    session.add(page_two, FakeResponse(500, None, text="boom"))

    client = make_client(session, max_retries=0)
    result = client.get_paginated(CONTRIBUTORS, params={"per_page": 100})

    assert result.count is None
    assert result.partial_count == 2
    assert result.status == STATUS_FAILED
    assert result.complete is False
    assert result.pages == 1


def test_pagination_stops_at_max_pages():
    session = FakeSession()
    page_two = f"{CONTRIBUTORS}?per_page=100&page=2"
    session.add(
        CONTRIBUTORS,
        FakeResponse(
            200,
            [{"login": "a"}],
            {"Link": f'<{page_two}>; rel="next"'},
        ),
        params={"per_page": 100},
    )

    client = make_client(session, max_pages=1)
    result = client.get_paginated(CONTRIBUTORS, params={"per_page": 100})

    assert result.count is None
    assert result.partial_count == 1
    assert result.status == STATUS_INCOMPLETE
    assert result.complete is False
    assert "max_pages=1" in (result.error or "")


def test_pagination_loop_is_detected():
    session = FakeSession()
    page_two = f"{CONTRIBUTORS}?per_page=100&page=2"
    session.add(
        CONTRIBUTORS,
        FakeResponse(
            200,
            [{"login": "a"}],
            {"Link": f'<{page_two}>; rel="next"'},
        ),
        params={"per_page": 100},
    )
    session.add(
        page_two,
        FakeResponse(
            200,
            [{"login": "b"}],
            {"Link": f'<{CONTRIBUTORS}?per_page=100>; rel="next"'},
        ),
    )

    result = make_client(session).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count is None
    assert result.status == STATUS_INCOMPLETE
    assert result.complete is False
    assert "loop" in (result.error or "").lower()
    assert len(session.calls) == 2


def test_pagination_link_without_next_terminates():
    session = FakeSession()
    page_id = f"{CONTRIBUTORS}?per_page=100&page=1"
    session.add(
        CONTRIBUTORS,
        FakeResponse(
            200,
            [{"login": "a"}],
            {"Link": f'<{page_id}>; rel="last"'},
        ),
        params={"per_page": 100},
    )

    result = make_client(session).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count == 1
    assert result.status == STATUS_OK
    assert result.complete is True


# ---------------------------------------------------------------------------
# Retry and rate-limit handling
# ---------------------------------------------------------------------------
def test_retries_transient_server_error_then_succeeds():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        [
            FakeResponse(503, None, text="unavailable"),
            FakeResponse(200, [{"login": "a"}]),
        ],
        params={"per_page": 100},
    )

    result = make_client(session, max_retries=2).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count == 1
    assert result.status == STATUS_OK
    assert len(session.calls) == 2


def test_retries_network_error_then_succeeds():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        [
            requests.ConnectionError("temporary"),
            FakeResponse(200, [{"login": "a"}]),
        ],
        params={"per_page": 100},
    )

    result = make_client(session, max_retries=1).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count == 1
    assert len(session.calls) == 2


def test_retries_rate_limit_using_retry_after():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        [
            FakeResponse(
                429,
                None,
                {"Retry-After": "0"},
                text="rate limit",
            ),
            FakeResponse(200, [{"login": "a"}]),
        ],
        params={"per_page": 100},
    )

    result = make_client(session, max_retries=1).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count == 1
    assert result.status == STATUS_OK
    assert len(session.calls) == 2


def test_retries_rate_limit_using_reset_header():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        [
            FakeResponse(
                403,
                None,
                {
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": "1005",
                },
                text="API rate limit exceeded",
            ),
            FakeResponse(200, [{"login": "a"}]),
        ],
        params={"per_page": 100},
    )

    result = make_client(
        session,
        max_retries=1,
        max_rate_limit_wait=10.0,
        clock=lambda: 1000.0,
    ).get_paginated(CONTRIBUTORS, params={"per_page": 100})

    assert result.count == 1
    assert result.status == STATUS_OK
    assert len(session.calls) == 2


def test_rate_limit_beyond_wait_budget_is_not_retried():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        FakeResponse(
            429,
            None,
            {"Retry-After": "3600"},
            text="rate limit",
        ),
        params={"per_page": 100},
    )

    result = make_client(
        session,
        max_retries=3,
        max_rate_limit_wait=60.0,
    ).get_paginated(CONTRIBUTORS, params={"per_page": 100})

    assert result.count is None
    assert result.status == STATUS_RATE_LIMITED
    assert result.complete is False
    assert len(session.calls) == 1


def test_forbidden_is_not_retried():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        FakeResponse(403, None, text="forbidden"),
        params={"per_page": 100},
    )

    result = make_client(session, max_retries=3).get_paginated(
        CONTRIBUTORS, params={"per_page": 100}
    )

    assert result.count is None
    assert result.status == STATUS_FORBIDDEN
    assert len(session.calls) == 1


def test_primary_rate_limit_header_is_detected():
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        FakeResponse(
            403,
            None,
            {"X-RateLimit-Remaining": "0"},
            text="API rate limit exceeded",
        ),
        params={"per_page": 100},
    )

    result = make_client(
        session,
        max_retries=0,
    ).get_paginated(CONTRIBUTORS, params={"per_page": 100})

    assert result.status == STATUS_RATE_LIMITED


# ---------------------------------------------------------------------------
# README / single objects
# ---------------------------------------------------------------------------
def test_readme_404_is_genuine_missing_readme():
    session = FakeSession()
    session.add(README, FakeResponse(404, None, text="Not Found"))

    result = fetch_readme(make_client(session), "acme", "widget")

    assert result.size == 0
    assert result.status == STATUS_EMPTY
    assert result.complete is True


def test_readme_success_returns_size():
    session = FakeSession()
    session.add(README, FakeResponse(200, {"size": 4096}))

    result = fetch_readme(make_client(session), "acme", "widget")

    assert result.size == 4096
    assert result.status == STATUS_OK
    assert result.complete is True


def test_readme_rate_limit_is_not_converted_to_zero():
    session = FakeSession()
    session.add(
        README,
        FakeResponse(
            403,
            None,
            {"X-RateLimit-Remaining": "0"},
            text="API rate limit exceeded",
        ),
    )

    result = fetch_readme(
        make_client(session, max_retries=0),
        "acme",
        "widget",
    )

    assert result.size is None
    assert result.status == STATUS_RATE_LIMITED
    assert result.complete is False


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def test_legacy_helpers_keep_integer_return_type(monkeypatch):
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        FakeResponse(200, [{"login": "a"}]),
        params={"per_page": 100},
    )
    monkeypatch.setattr(collector, "_DEFAULT_CLIENT", make_client(session))

    assert collector.get_contributors("acme", "widget") == 1


def test_legacy_helper_failure_keeps_old_zero_fallback(monkeypatch):
    session = FakeSession()
    session.add(
        CONTRIBUTORS,
        FakeResponse(500, None, text="boom"),
        params={"per_page": 100},
    )
    monkeypatch.setattr(
        collector,
        "_DEFAULT_CLIENT",
        make_client(session, max_retries=0),
    )

    # predict.py expects an int; the collector itself never uses this fallback.
    assert collector.get_contributors("acme", "widget") == 0


def test_response_cache_avoids_duplicate_calls():
    session = FakeSession()
    session.add(BASE, FakeResponse(200, repo_payload("widget")))

    client = make_client(session)
    first = client.get_object(BASE)
    second = client.get_object(BASE)

    assert first.status == STATUS_OK
    assert second.status == STATUS_OK
    assert len(session.calls) == 1


# ---------------------------------------------------------------------------
# Metadata shape
# ---------------------------------------------------------------------------
def test_extract_metadata_is_backwards_compatible():
    record = extract_metadata(
        repo_payload("widget"),
        contributors=3,
        releases=0,
        branches=2,
        readme_size=100,
        category="Hobby",
    )

    assert record["owner"] == "acme"
    assert record["repository"] == "widget"
    assert record["contributors"] == 3
    assert "snapshot_timestamp" not in record
    assert "contributors_status" not in record


def test_extract_metadata_adds_collection_metadata():
    record = extract_metadata(
        repo_payload("widget"),
        contributors=3,
        releases=None,
        branches=2,
        readme_size=None,
        category="Hobby",
        snapshot_timestamp="2026-12-06T00:00:00+00:00",
        collection_status="partial",
        subresource_statuses={
            "contributors": STATUS_OK,
            "releases": STATUS_RATE_LIMITED,
            "branches": STATUS_OK,
            "readme": STATUS_FAILED,
        },
        subresource_complete={
            "contributors": True,
            "releases": False,
            "branches": True,
            "readme": False,
        },
        subresource_pages={
            "contributors": 2,
            "releases": 0,
            "branches": 1,
        },
        collection_error="releases: HTTP 429",
    )

    assert record["snapshot_timestamp"] == "2026-12-06T00:00:00+00:00"
    assert record["collection_status"] == "partial"
    assert record["contributors_status"] == STATUS_OK
    assert record["releases_status"] == STATUS_RATE_LIMITED
    assert record["releases_complete"] is False
    assert record["contributors_pages"] == 2
    assert record["collection_error"] == "releases: HTTP 429"


# ---------------------------------------------------------------------------
# End-to-end collection with a fake API
# ---------------------------------------------------------------------------
def _register_repo(session: FakeSession, name: str, *, fail_contributors=False):
    repo_url = f"https://api.github.com/repos/acme/{name}"
    contributors = f"{repo_url}/contributors"
    releases = f"{repo_url}/releases"
    branches = f"{repo_url}/branches"
    readme = f"{repo_url}/readme"

    session.add(repo_url, FakeResponse(200, repo_payload(name)))

    if fail_contributors:
        session.add(
            contributors,
            FakeResponse(500, None, text="boom"),
            params={"per_page": 100},
        )
    else:
        page_two = f"{contributors}?per_page=100&page=2"
        session.add(
            contributors,
            FakeResponse(
                200,
                [{"login": "a"}, {"login": "b"}],
                {"Link": f'<{page_two}>; rel="next"'},
            ),
            params={"per_page": 100},
        )
        session.add(page_two, FakeResponse(200, [{"login": "c"}]))

    session.add(releases, FakeResponse(200, []), params={"per_page": 100})
    session.add(
        branches,
        FakeResponse(200, [{"name": "main"}]),
        params={"per_page": 100},
    )
    session.add(readme, FakeResponse(200, {"size": 42}))


def test_collect_data_writes_status_columns_and_sidecar(tmp_path):
    session = FakeSession()
    _register_repo(session, "one")
    _register_repo(session, "two", fail_contributors=True)

    input_path = tmp_path / "repositories.csv"
    pd.DataFrame(
        [
            {"owner": "acme", "repository": "one", "category": "Hobby"},
            {"owner": "acme", "repository": "two", "category": "New"},
        ]
    ).to_csv(input_path, index=False)

    output_path = tmp_path / "fresh.csv"
    client = make_client(session, max_retries=0)

    df, _metadata = collector.collect_data(
        input_file=input_path,
        output_file=output_path,
        client=client,
        show_progress=False,
    )

    assert len(df) == 2
    one = df[df["repository"] == "one"].iloc[0]
    two = df[df["repository"] == "two"].iloc[0]

    assert one["contributors"] == 3
    assert one["contributors_pages"] == 2
    assert one["collection_status"] == "complete"
    assert one["readme_size"] == 42

    assert pd.isna(two["contributors"])
    assert two["contributors_status"] == STATUS_FAILED
    assert two["collection_status"] == "partial"

    sidecar = output_path.with_suffix(".meta.json")
    assert sidecar.exists()

    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    assert saved["collected_repositories"] == 2
    assert saved["requested_repositories"] == 2
    assert saved["failed_repositories"] == []
    assert saved["subresource_status_counts"]["contributors"][STATUS_FAILED] == 1
    assert "snapshot_timestamp" in saved
    assert saved["config"]["authenticated"] is True


def test_collect_data_records_repository_failures(tmp_path):
    session = FakeSession()
    repo_url = "https://api.github.com/repos/acme/missing"
    session.add(repo_url, FakeResponse(404, None, text="Not Found"))

    input_path = tmp_path / "repositories.csv"
    pd.DataFrame(
        [{"owner": "acme", "repository": "missing", "category": "New"}]
    ).to_csv(input_path, index=False)

    df, metadata = collector.collect_data(
        input_file=input_path,
        output_file=tmp_path / "fresh.csv",
        client=make_client(session, max_retries=0),
        show_progress=False,
    )

    assert df.empty
    assert len(metadata["failed_repositories"]) == 1
    assert metadata["failed_repositories"][0]["status"] == STATUS_NOT_FOUND


def test_collect_data_refuses_to_overwrite_existing_file(tmp_path):
    existing = tmp_path / "fresh.csv"
    existing.write_text("do not touch", encoding="utf-8")

    with pytest.raises(SystemExit):
        collector.collect_data(
            input_file=tmp_path / "repositories.csv",
            output_file=existing,
            client=make_client(FakeSession()),
            show_progress=False,
        )

    assert existing.read_text(encoding="utf-8") == "do not touch"


def test_collect_data_refuses_to_overwrite_legacy_dataset(tmp_path, monkeypatch):
    legacy = tmp_path / "repository_dataset.csv"
    legacy.write_text("legacy", encoding="utf-8")
    monkeypatch.setattr(collector, "LEGACY_OUTPUT_FILE", legacy)

    with pytest.raises(SystemExit):
        collector.collect_data(
            input_file=tmp_path / "repositories.csv",
            output_file=legacy,
            client=make_client(FakeSession()),
            show_progress=False,
        )

    assert legacy.read_text(encoding="utf-8") == "legacy"


def test_default_output_is_not_the_legacy_dataset():
    args = build_parser().parse_args([])

    assert args.output == str(collector.DEFAULT_OUTPUT_FILE)
    assert collector.DEFAULT_OUTPUT_FILE != collector.LEGACY_OUTPUT_FILE
    assert collector.OUTPUT_FILE == collector.DEFAULT_OUTPUT_FILE
