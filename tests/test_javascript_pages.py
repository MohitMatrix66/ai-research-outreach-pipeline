"""Optional: JavaScript-built faculty pages through Playwright. Skipped if no browser is available."""

from __future__ import annotations

import shutil

import pytest

from src.crawler import Crawler
from src.fetcher import Fetcher
from src.utils import JsonCache


def _browser_path() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        path = shutil.which(name)
        if path:
            return path
    return ""   # use Playwright's own Chromium (after `playwright install chromium`)


def test_js_directory_needs_rendering(site_url, test_cfg, tmp_path):
    plain = Fetcher(test_cfg["crawler"], JsonCache(tmp_path / "plain"))
    listings, _ = Crawler(plain, test_cfg["crawler"]).discover(f"{site_url}/js/faculty.html")
    assert listings == [] or listings[0].people_found == 0      # nothing visible without JavaScript

    pytest.importorskip("playwright")
    cfg = dict(test_cfg["crawler"], render_javascript=True, browser_executable_path=_browser_path())
    try:
        fetcher = Fetcher(cfg, JsonCache(tmp_path / "rendered"))
    except Exception as exc:  # no browser installed
        pytest.skip(f"No browser for Playwright: {exc}")
    try:
        listings, _ = Crawler(fetcher, cfg).discover(f"{site_url}/js/faculty.html")
    finally:
        fetcher.close()
    assert listings and listings[0].people_found == 4
