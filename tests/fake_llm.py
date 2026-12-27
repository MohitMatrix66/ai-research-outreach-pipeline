"""A stand-in for LLMClient used in tests: no network, deterministic answers.

It answers each prompt the way a careful model would for the fake university site, using the
rule-based extractors, and it deliberately misbehaves in a few ways (an invented professor, a
skipped batch item) so the pipeline's guards and retries get exercised.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from urllib.parse import urlparse

from src.extractor import heuristic_profile, prepare_profile_page
from src.fetcher import Page
from src.html_tools import LinkMap, clean_soup, element_text, find_person_entries, make_soup
from src.matcher import keyword_judgment, tokenize
from src.schemas import (JudgeBatch, Judgment, ListingEntry, ListingExtraction, ProfileBatch, ResearchProfile,
                         level_for_score)


class FakeLLM:
    model = "fake-gemini"

    def __init__(self, cache, site_dir: Path, port: int):
        self.cache = cache
        self.site_dir = site_dir
        self.port = port
        self.stats = {"calls": 0, "cache_hits": 0, "tokens": 0, "retries": 0, "embedding_calls": 0}
        self.prompts: list[tuple[str, str]] = []
        self.profile: ResearchProfile | None = None
        self._skipped_once = False

    def _html(self, url: str) -> str:
        path = self.site_dir / urlparse(url).path.lstrip("/")
        return path.read_text(encoding="utf-8").replace("{{EXT}}", f"http://127.0.0.1:{self.port}")

    def generate_json(self, prompt, schema_model, system=None, cache_key=None):
        self.stats["calls"] += 1
        self.prompts.append((schema_model.__name__, prompt))

        if schema_model is ResearchProfile:
            block = prompt.split("STUDENT INTEREST LIST", 1)[1].split("RESUME TEXT", 1)[0]
            interests = re.findall(r"^- (.+)$", block, re.M)
            self.profile = ResearchProfile(
                summary="Student working on EMG signal processing and gait analysis.",
                core_research_areas=interests,
                methods_and_techniques=["non-negative matrix factorization", "wavelet denoising"],
                application_domains=["rehabilitation", "prosthetics"],
                related_fields=["motor control"],
                keywords=["EMG", "gait", "biomechanics", "muscle synergies", "wearable sensors", "exoskeleton"],
                relevant_departments=["Biomedical Engineering", "Mechanical Engineering"])
            return self.profile

        if schema_model is ListingExtraction:
            url = re.search(r"PAGE URL: (\S+)", prompt).group(1)
            soup = make_soup(self._html(url))
            links = LinkMap()
            cleaned = clean_soup(soup)
            element_text(cleaned.body or cleaned, url, links)
            faculty = [ListingEntry(name=e["name"], designation=e["designation"], department="", email=e["email"],
                                    research_areas=e["research_areas"],
                                    profile_link_id=links.by_url.get(e["profile_url"], 0))
                       for e in find_person_entries(soup, url) if not e["is_staff"]]
            # A hallucination the guards must remove:
            faculty.append(ListingEntry(name="Invented Person", designation="Professor", department="",
                                        email="fake@nowhere.edu",
                                        research_areas=["EMG"], profile_link_id=999))
            return ListingExtraction(is_faculty_directory=True, page_institution="Northfield Institute of Technology",
                                     page_department="", faculty=faculty)

        if schema_model is ProfileBatch:
            pages = re.findall(r"=== PAGE (\d+) ===\nURL: (\S+)", prompt)
            results = []
            for pid, url in pages:
                pp = prepare_profile_page(Page(url=url, final_url=url, html=self._html(url)))
                results.append(heuristic_profile(pp, int(pid)))
            if len(results) > 1 and not self._skipped_once:   # skip one item: pipeline must re-ask
                self._skipped_once = True
                results = results[:-1]
            return ProfileBatch(results=results)

        if schema_model is JudgeBatch:
            professors = prompt.split("PROFESSORS", 1)[1]
            results = []
            for pid, block in re.findall(r"\[P(\d+)\](.*?)(?=\n\[P\d+\]|\Z)", professors, re.S):
                score, matched = keyword_judgment(self.profile, block)
                results.append(Judgment(professor_id=int(pid), score=score, match_level=level_for_score(score),
                                        matching_areas=matched, reason="fake reason",
                                        talking_point="fake talking point" if score >= 50 else ""))
            return JudgeBatch(results=results)

        raise AssertionError(f"Unexpected schema {schema_model}")

    def embed(self, texts):
        """Hashed bag-of-words vectors: similar texts get similar vectors."""
        self.stats["embedding_calls"] += 1
        vectors = []
        for text in texts:
            vec = [0.0] * 64
            for tok in tokenize(text):
                vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors
