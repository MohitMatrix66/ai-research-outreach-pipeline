"""End-to-end runs against the fake university website served on localhost."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pytest

from src.pipeline import PipelineError, run_pipeline
from src.utils import JsonCache

from .conftest import SITE
from .fake_llm import FakeLLM

RELEVANT = {"Ananya Rao", "Rohan Mehta", "Vikram Iyer"}
IRRELEVANT = {"Thomas Mathew", "Leela Menon", "Kavita Desai", "Sunita Joshi", "Rajesh Kumar"}
NEVER = {"Suresh Pillai", "Invented Person", "Hidden Person", "Secret Scholar", "Blocked Researcher"}


def _sheet(path: Path, name: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=name)


def test_keyword_mode_from_university_homepage(site_url, test_cfg, resume_path):
    """No API: start at the home page, discover all four departments, rank, write Excel."""
    result = run_pipeline(resume_path, f"{site_url}/index.html", test_cfg, use_llm=False)
    assert result.excel_path.exists() and result.excel_path.parent == Path(test_cfg["paths"]["output_dir"])

    ranked = _sheet(result.excel_path, "Ranked Professors")
    excluded = _sheet(result.excel_path, "Filtered Out")
    kept_names = set(ranked["Professor"])
    all_names = kept_names | set(excluded["Professor"])

    assert RELEVANT <= kept_names
    assert not (IRRELEVANT & kept_names)
    assert not (NEVER & all_names)                       # staff, robots.txt-blocked pages
    assert {"Arjun Nair", "Sunita Joshi"} <= all_names    # found via the "Next" page
    assert list(ranked["Rank"]) == list(range(1, len(ranked) + 1))
    assert ranked["Match Score"].is_monotonic_decreasing

    emails = dict(zip(ranked["Professor"], ranked["Email"]))
    assert emails["Ananya Rao"] == "arao@northfield.edu"          # Cloudflare-protected on her page
    assert emails["Rohan Mehta"] == "rohan.mehta@northfield.edu"  # "(at) (dot)" form
    assert emails["Vikram Iyer"] == "vikram.iyer@northfield.edu"  # profile on another website

    summary = dict(zip(*[_sheet(result.excel_path, "Run Summary")[c] for c in ("Item", "Value")]))
    assert summary["University"] == "Northfield Institute of Technology"
    assert "keyword" in str(summary["Mode"])


def test_gemini_mode_with_fake_model(site_url, test_cfg, resume_path):
    """All LLM code paths (directory reading, batched profiles, judging, embeddings, guards)."""
    port = urlparse(site_url).port
    llm = FakeLLM(JsonCache(Path(test_cfg["paths"]["cache_dir"]) / "llm"), SITE, port)
    result = run_pipeline(resume_path, f"{site_url}/departments.html", test_cfg, llm=llm)

    ranked = _sheet(result.excel_path, "Ranked Professors")
    excluded = _sheet(result.excel_path, "Filtered Out")
    kept_names = set(ranked["Professor"])
    all_names = kept_names | set(excluded["Professor"])
    assert RELEVANT <= kept_names
    assert not (IRRELEVANT & kept_names)
    assert not (NEVER & all_names)                       # invented person removed by the guards
    assert set(ranked["Scored By"]) == {"gemini"}
    assert ranked["Talking Point For Your Email"].fillna("").str.len().gt(0).all()

    kinds = [k for k, _ in llm.prompts]
    assert kinds[0] == "ResearchProfile"
    assert "ListingExtraction" in kinds and "ProfileBatch" in kinds and "JudgeBatch" in kinds
    listing_prompt = next(p for k, p in llm.prompts if k == "ListingExtraction")
    assert "[L1]" in listing_prompt and "test.student@example.com" not in "".join(p for _, p in llm.prompts)
    assert "Rohan Mehta" in kept_names


def test_start_page_that_is_already_a_directory(site_url, test_cfg, resume_path):
    result = run_pipeline(resume_path, f"{site_url}/me/people.html", test_cfg, use_llm=False)
    names = set(result.summary and _sheet(result.excel_path, "Ranked Professors")["Professor"]) | \
        set(_sheet(result.excel_path, "Filtered Out")["Professor"])
    assert names == {"Rohan Mehta", "Kavita Desai", "Arjun Nair", "Sunita Joshi"}   # page 1 + page 2 only
    assert result.summary["Directory pages found"] == 2


def test_cache_makes_second_run_offline(site_url, test_cfg, resume_path):
    run_pipeline(resume_path, f"{site_url}/me/people.html", test_cfg, use_llm=False)
    test_cfg["crawler"]["timeout_seconds"] = 0.001       # any real request would now fail
    second = run_pipeline(resume_path, f"{site_url}/me/people.html", test_cfg, use_llm=False)
    assert len(second.kept) + len(second.excluded) == 4


def test_unreachable_site_gives_clear_error(test_cfg, resume_path):
    with pytest.raises(PipelineError, match="Could not open"):
        run_pipeline(resume_path, "http://localhost:9/nothing.html", test_cfg, use_llm=False)
