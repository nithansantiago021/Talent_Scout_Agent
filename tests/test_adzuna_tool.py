import pytest

from src.adzuna_tool import dedupe_postings, normalize_posting, search_adzuna_jobs


def test_fixture_search_returns_normalized_postings(monkeypatch):
    """Verify fixture mode loads real postings without calling the live API."""
    monkeypatch.setenv("USE_FIXTURE", "1")
    rows = search_adzuna_jobs.invoke(
        {"country": "in", "what": "Data Analyst", "where": "Bangalore", "results_per_page": 5}
    )
    assert len(rows) == 5
    assert rows[0].salary_currency == "INR"
    assert rows[0].id


def test_normalize_strips_html_and_fixes_swapped_salaries():
    """Verify HTML tags are cleaned and inverted salary min/max are corrected."""
    raw = {
        "id": "101",
        "title": "<b>Senior Data Analyst</b> &amp; BI",
        "description": "<p>SQL &amp; Python</p>",
        "salary_min": 1500000,
        "salary_max": 1200000,
        "salary_is_predicted": "0",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bengaluru"},
    }
    posting = normalize_posting(raw, "in")
    assert posting.title == "Senior Data Analyst & BI"
    assert posting.description == "SQL & Python"
    assert posting.salary_min == 1200000.0
    assert posting.salary_max == 1500000.0
    assert posting.salary_is_predicted is False


def test_dedupe_preserves_order_and_backfills_missing_salary():
    """Verify duplicate IDs merge cleanly and keep disclosed salary values."""
    first = normalize_posting({"id": "202", "title": "Analyst", "salary_min": None}, "in")
    second = normalize_posting({"id": "202", "title": "Analyst", "salary_min": 900000}, "in")
    deduped = dedupe_postings([first, second])
    assert len(deduped) == 1
    assert deduped[0].salary_min == 900000.0


def test_normalize_survives_messy_null_fields():
    """Missing ids, non-dict company/location, and junk salaries normalize safely."""
    posting = normalize_posting({
        "id": None, "title": None, "company": "Acme", "location": ["Bengaluru"],
        "description": None, "salary_min": "N/A", "salary_max": " 1,200,000 ",
        "created": None, "salary_is_predicted": None,
    }, "in")
    assert posting.id == "" and posting.title == "Untitled role"
    assert posting.company is None and posting.location is None
    assert posting.salary_min is None and posting.salary_max == 1200000.0
    assert posting.salary_currency == "INR" and posting.salary_is_predicted is False
