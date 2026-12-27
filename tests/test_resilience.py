"""What happens when Gemini misbehaves: cut-off answers, quota running out."""

from __future__ import annotations

import re

from src.crawler import ListingPage
from src.extractor import extract_directory, extract_profiles, prepare_profile_page
from src.fetcher import Page
from src.html_tools import make_soup
from src.llm_client import LLMError, QuotaExhaustedError
from src.matcher import judge_professors
from src.profile_builder import keyword_profile
from src.schemas import ListingEntry, ListingExtraction, Professor
from src.utils import JsonCache

from .conftest import SITE


class PieceReader:
    """Reads 'Dr. Person N [Ln]' lines; fails (like a cut-off answer) when the piece is too long."""

    def __init__(self, cache, max_piece: int):
        self.cache, self.max_piece, self.calls = cache, max_piece, 0
        self.stats = {"calls": 0, "cache_hits": 0, "tokens": 0}

    def generate_json(self, prompt, schema_model, system=None, cache_key=None):
        self.calls += 1
        piece = prompt.split("PAGE TEXT:", 1)[1]
        if len(piece) > self.max_piece:
            raise LLMError("Gemini returned JSON in the wrong shape: answer was cut off")
        found = re.findall(r"(Person \d+) \[L(\d+)\]", piece)
        return ListingExtraction(is_faculty_directory=True, page_institution="Big University", page_department="",
                                 faculty=[ListingEntry(name=n, designation="Professor", department="Engineering", email="",
                                                       research_areas=[],
                                                       profile_link_id=int(i)) for n, i in found])


class QuotaGone:
    def __init__(self, cache):
        self.cache = cache

    def generate_json(self, *args, **kwargs):
        raise QuotaExhaustedError("daily quota used up")


def _big_directory(n: int) -> ListingPage:
    rows = "".join(f'<li><a href="/p/{i}.html">Dr. Person {i}</a> Professor of Engineering. '
                   f'Research interests: robotics, control, signal processing, topic number {i}.</li>'
                   for i in range(1, n + 1))
    html = f"<html><head><title>Faculty | Big University</title></head><body><ul>{rows}</ul></body></html>"
    page = Page(url="http://big.example/faculty", final_url="http://big.example/faculty", html=html)
    return ListingPage(page=page, soup=make_soup(html), title="Faculty | Big University", people_found=n)


def test_long_directory_is_split_until_answers_fit(tmp_path):
    reader = PieceReader(JsonCache(tmp_path), max_piece=6000)
    entries = extract_directory(_big_directory(150), reader, max_chars=30000)
    assert len({e.name for e in entries}) == 150
    assert reader.calls > 2
    assert entries[0].profile_url == "http://big.example/p/1.html"


def test_quota_during_judging_falls_back_to_keywords(tmp_path):
    profile = keyword_profile("", ["Gait analysis", "Surface EMG signal processing"])
    profs = [Professor(name="A B", research_interests=["gait analysis", "surface EMG signal processing"]),
             Professor(name="C D", research_interests=["medieval history"])]
    judge_professors(profile, profs, QuotaGone(JsonCache(tmp_path)))
    assert all(p.scored_by.startswith("keyword") for p in profs)
    assert profs[0].llm_score > profs[1].llm_score


def test_quota_during_profile_reading_falls_back_to_rules(tmp_path):
    html = (SITE / "me/profiles/rohan-mehta.html").read_text(encoding="utf-8")
    pp = prepare_profile_page(Page(url="http://x/rohan", final_url="http://x/rohan", html=html))
    results = extract_profiles([pp], QuotaGone(JsonCache(tmp_path)))
    assert results["http://x/rohan"].name == "Rohan Mehta"
    assert results["http://x/rohan"].email == "rohan.mehta@northfield.edu"


class FailsOnBigBatches:
    """Scores single professors fine but fails on batches of more than 2 (like a cut-off answer)."""

    def __init__(self, cache):
        self.cache, self.calls = cache, 0

    def generate_json(self, prompt, schema_model, system=None, cache_key=None):
        from src.schemas import JudgeBatch, Judgment
        self.calls += 1
        ids = [int(i) for i in re.findall(r"^\[P(\d+)\]", prompt, re.M)]
        if len(ids) > 2:
            raise LLMError("Gemini returned JSON in the wrong shape")
        return JudgeBatch(results=[Judgment(professor_id=i, score=80, match_level="Good", matching_areas=["x"],
                                            reason="r", talking_point="t") for i in ids])


def test_failing_judge_batch_is_split(tmp_path):
    profile = keyword_profile("", ["Gait analysis"])
    profs = [Professor(name=f"Prof Number{i}", research_interests=["gait analysis"]) for i in range(7)]
    judge_professors(profile, profs, FailsOnBigBatches(JsonCache(tmp_path)), batch_size=7)
    assert all(p.scored_by == "gemini" and p.llm_score == 80 for p in profs)
