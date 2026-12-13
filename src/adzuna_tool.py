"""Adzuna search tool: fetch postings with retries, normalize, and deduplicate.

Set ``USE_FIXTURE=1`` to serve ``tests/fixtures/adzuna_sample.json`` instead of
calling the live API. Without fixture mode, ``ADZUNA_APP_ID`` and
``ADZUNA_APP_KEY`` must be present in the environment.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, cast

import httpx
from langchain_core.tools import tool

from src.schemas import CountryCode, JobPosting

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "adzuna_sample.json"
COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}
SORT_OPTIONS = ("relevance", "date", "salary")
MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_CAP_SECONDS = 8.0
REQUEST_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")


class AdzunaError(RuntimeError):
    """Raised when an Adzuna search cannot be completed."""


def strip_html(value: object) -> str:
    """Unescape entities, drop tags, and collapse whitespace."""
    text = html.unescape(TAG_PATTERN.sub(" ", str(value or "")))
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def _as_float(value: object) -> float | None:
    """Return a positive float, treating missing/zero/garbage salaries as unknown."""
    try:
        number = float(str(value).replace(",", "")) if value is not None else 0.0
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def normalize_posting(raw: dict[str, Any], country: CountryCode) -> JobPosting:
    """Convert one raw Adzuna result into a clean ``JobPosting``."""
    salary_min = _as_float(raw.get("salary_min"))
    salary_max = _as_float(raw.get("salary_max"))
    if salary_min and salary_max and salary_min > salary_max:
        salary_min, salary_max = salary_max, salary_min
    company = raw.get("company")
    location = raw.get("location")
    company = company if isinstance(company, dict) else {}
    location = location if isinstance(location, dict) else {}
    return JobPosting(
        id=str(raw.get("id") or "").strip(),
        title=strip_html(raw.get("title")) or "Untitled role",
        country=country,
        company=strip_html(company.get("display_name")) or None,
        location=strip_html(location.get("display_name")) or None,
        description=strip_html(raw.get("description")),
        created=strip_html(raw.get("created")) or None,
        contract_time=strip_html(raw.get("contract_time")) or None,
        contract_type=strip_html(raw.get("contract_type")) or None,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=COUNTRY_CURRENCY.get(country),
        salary_is_predicted=_as_bool(raw.get("salary_is_predicted")),
        redirect_url=strip_html(raw.get("redirect_url")) or None,
    )


def dedupe_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Collapse repeat ids (pagination overlap) while keeping first-seen order.

    When a later duplicate carries salary data the first copy lacks, keep the
    richer values so statistics do not silently lose disclosed pay.
    """
    unique: dict[str, JobPosting] = {}
    for posting in postings:
        key = posting.id or f"{posting.title}|{posting.company}|{posting.location}".casefold()
        first = unique.get(key)
        if first is None:
            unique[key] = posting
            continue
        unique[key] = first.model_copy(update={
            "salary_min": first.salary_min if first.salary_min is not None else posting.salary_min,
            "salary_max": first.salary_max if first.salary_max is not None else posting.salary_max,
            "description": first.description or posting.description,
        })
    return list(unique.values())


def _backoff_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(float(retry_after), BACKOFF_CAP_SECONDS)
        except ValueError:
            pass
    return min(BACKOFF_BASE_SECONDS * 2**attempt, BACKOFF_CAP_SECONDS)


def _credentials() -> tuple[str, str]:
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        raise AdzunaError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY, or USE_FIXTURE=1, before searching Adzuna.")
    return app_id, app_key


def _request(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """GET with exponential backoff for 429, 5xx, and network timeouts."""
    last_error = "unknown error"
    for attempt in range(MAX_ATTEMPTS):
        retry_after: str | None = None
        try:
            response = httpx.get(url, params=params, timeout=REQUEST_TIMEOUT)
        except httpx.TimeoutException:
            last_error = "request timed out"
        except httpx.TransportError as exc:
            last_error = f"network error: {exc}"
        else:
            if response.status_code < 400:
                return response.json()
            if response.status_code != 429 and response.status_code < 500:
                raise AdzunaError(
                    f"Adzuna rejected the request: HTTP {response.status_code} - {response.text[:200]}"
                )
            retry_after = response.headers.get("Retry-After")
            last_error = f"HTTP {response.status_code}"
        if attempt == MAX_ATTEMPTS - 1:
            break
        delay = _backoff_delay(attempt, retry_after)
        logger.warning("Adzuna attempt %d/%d failed (%s); retrying in %.1fs",
                       attempt + 1, MAX_ATTEMPTS, last_error, delay)
        time.sleep(delay)
    raise AdzunaError(f"Adzuna search failed after {MAX_ATTEMPTS} attempts: {last_error}")


def _fixture_enabled() -> bool:
    return os.getenv("USE_FIXTURE", "").strip() == "1"


def _fixture_postings(country: CountryCode, what: str, where: str | None,
                      results_per_page: int, page: int) -> list[JobPosting]:
    rows: list[dict[str, Any]] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["results"]
    tokens = [token for token in f"{what} {where or ''}".casefold().split() if len(token) > 2]
    if tokens:
        matched = [
            row for row in rows
            if any(token in (
                f"{row.get('title', '')} {row.get('description', '')} "
                f"{(row.get('location') or {}).get('display_name', '')}"
            ).casefold() for token in tokens)
        ]
        if not matched:
            logger.info("No fixture rows matched %r; serving the canned sample.", what)
        rows = matched or rows
    start = (page - 1) * results_per_page
    return [normalize_posting(row, country) for row in rows[start:start + results_per_page] if row.get("id")]


def _validated(country: str, what: str, results_per_page: int, page: int,
               sort_by: str) -> tuple[CountryCode, str]:
    key = country.strip().lower()
    if key not in COUNTRY_CURRENCY:
        raise ValueError(f"Unsupported country {country!r}; expected one of {sorted(COUNTRY_CURRENCY)}.")
    if not what.strip():
        raise ValueError("'what' must contain at least one search keyword.")
    if not 1 <= results_per_page <= 50:
        raise ValueError("results_per_page must be between 1 and 50 (Adzuna limit).")
    if page < 1:
        raise ValueError("page must be 1 or greater.")
    sort = sort_by.strip().lower()
    if sort not in SORT_OPTIONS:
        raise ValueError(f"sort_by must be one of {SORT_OPTIONS}.")
    return cast(CountryCode, key), sort


@tool
def search_adzuna_jobs(
    country: CountryCode,
    what: str,
    where: str | None = None,
    results_per_page: int = 50,
    page: int = 1,
    sort_by: str = "relevance",
) -> list[JobPosting]:
    """Search Adzuna for job postings and return normalized, deduplicated results.

    Args:
        country: Adzuna market code, e.g. 'gb', 'us', 'in', 'de'.
        what: Search keywords describing the role, e.g. 'data analyst'.
        where: Optional city, region, or country phrase to narrow the search.
        results_per_page: Page size between 1 and 50 (Adzuna maximum).
        page: 1-based page number.
        sort_by: One of 'relevance', 'date', or 'salary'.

    Returns:
        Postings with HTML stripped, salaries normalized to an annual local
        currency amount, and duplicate ids removed.
    """
    country_code, sort = _validated(country, what, results_per_page, page, sort_by)
    if _fixture_enabled():
        postings = _fixture_postings(country_code, what, where, results_per_page, page)
    else:
        app_id, app_key = _credentials()
        params: dict[str, Any] = {
            "app_id": app_id,
            "app_key": app_key,
            "what": what.strip(),
            "results_per_page": results_per_page,
            "sort_by": sort,
        }
        if where and where.strip():
            params["where"] = where.strip()
        url = f"{ADZUNA_BASE_URL}/{country_code}/search/{page}"
        payload = _request(url, params)
        postings = [
            normalize_posting(row, country_code)
            for row in payload.get("results", [])
            if row.get("id")
        ]
    return dedupe_postings(postings)
