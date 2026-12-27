"""Turn the resume + interest list into a structured ResearchProfile."""

from __future__ import annotations

import logging
import re
from collections import Counter

from .llm_client import LLMClient
from .matcher import plain_words
from .prompts import PROFILE_PROMPT, PROFILE_SYSTEM, PROMPT_VERSION
from .schemas import ResearchProfile
from .utils import clean_list, sha256, truncate

log = logging.getLogger(__name__)


def build_research_profile(resume_text: str, interests: list[str], llm: LLMClient | None) -> ResearchProfile:
    if llm is None:
        return keyword_profile(resume_text, interests)
    interests_block = "\n".join(f"- {i}" for i in interests) or "(no interest list given: infer from the resume)"
    prompt = PROFILE_PROMPT.format(interests=interests_block, resume=truncate(resume_text, 20000))
    key = sha256(PROMPT_VERSION, "profile", resume_text, interests_block)
    profile = llm.generate_json(prompt, ResearchProfile, system=PROFILE_SYSTEM, cache_key=key)
    # The interest list is the user's own words: make sure none of it gets lost.
    profile.core_research_areas = clean_list(list(interests) + profile.core_research_areas, max_items=14)
    profile.keywords = clean_list(profile.keywords, max_items=50, max_len=60)
    return profile


def keyword_profile(resume_text: str, interests: list[str]) -> ResearchProfile:
    """Offline profile (no API): your interests + the most frequent technical words in the resume."""
    counts = Counter(plain_words(resume_text))
    interest_words = [w for i in interests for w in plain_words(i)]
    frequent = [w for w, n in counts.most_common(80) if n >= 2 and not re.fullmatch(r"[\d\-]+", w)]
    keywords = clean_list([*interests, *interest_words, *frequent[:25]], max_items=50, max_len=60)
    return ResearchProfile(
        summary="Research interests: " + "; ".join(interests) if interests else "Profile built from the resume.",
        core_research_areas=clean_list(interests, max_items=14) or frequent[:8],
        methods_and_techniques=[],
        application_domains=[],
        related_fields=[],
        keywords=keywords,
        relevant_departments=[],
    )
