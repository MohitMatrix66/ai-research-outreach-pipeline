"""Second source of research information: OpenAlex, a free public database of published papers.

Many university pages show only a name, a job title and an email. For those professors this module
looks up what they publish: their main research topics and their newest paper titles.

The danger is mixing up two people with the same name, so a person is accepted only if
* OpenAlex links them to the same university, and
* the last name is the same and the first name is the same or a spelling variant (Dmitry / Dmitriy).
A bare initial ("D. Smirnov") is not enough, and two equally likely people are both refused.

Only the professor's public name and university are sent. Nothing about you is sent.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from difflib import SequenceMatcher

import requests

from .crawler import registered_domain
from .schemas import Professor
from .utils import JsonCache, chunks, clean_list, sha256, truncate

log = logging.getLogger(__name__)

API = "https://api.openalex.org"
SOURCE_NAME = "OpenAlex (published papers)"
_CYRILLIC_LOOKALIKES = str.maketrans("АВЕКМНОРСТХаеорсух", "ABEKMHOPCTXaeopcyx")


class OpenAlexLimit(RuntimeError):
    """The free daily allowance is used up, or the service cannot be reached."""


def name_tokens(name: str) -> list[str]:
    """'Olga A. Petrová' -> ['olga', 'a', 'petrova']"""
    text = unicodedata.normalize("NFKD", (name or "").translate(_CYRILLIC_LOOKALIKES))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    return re.findall(r"[a-z]+", re.sub(r"['’`]", "", text))


def _spelling(token: str) -> str:
    """One form for the usual ways to write a name in Latin letters: Aleksey = Alexei, Hassan = Hasan."""
    for old, new in (("ks", "x"), ("kh", "h"), ("y", "i"), ("j", "i")):
        token = token.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", token)


def person_key(name: str) -> str:
    """Same key for spelling variants of one name: "Minh-Duc Tran" = "Minh Duc Tran"."""
    return " ".join(_spelling(t) for t in name_tokens(name))


def _search_forms(last_name: str) -> list[str]:
    """Dubovskiy is also written Dubovsky, Dubovski or Dubovskii."""
    m = re.fullmatch(r"(\w+sk)(?:iy|ii|y|i|yi)", last_name)
    return [m.group(1) + end for end in ("iy", "ii", "y", "i")] if m else [last_name]


def _same_first_name(a: str, b: str) -> bool:
    a, b = _spelling(a), _spelling(b)
    if a == b:
        return True
    # Aleksandr / Alexander: only an inner vowel differs. Not Maria / Marina and not Amit / Amita.
    consonants = [re.sub(r"[aeiou]", "", x) for x in (a, b)]
    return a[0] == b[0] and consonants[0] == consonants[1] and (a[-1] in "aeiou") == (b[-1] in "aeiou") \
        and SequenceMatcher(None, a, b).ratio() >= 0.85


def same_name(wanted: str, candidate: str) -> bool:
    """Same last name, and first names equal or spelling variants. Initials alone do not count."""
    a, b = name_tokens(wanted), name_tokens(candidate)
    if len(a) < 2 or len(b) < 2 or _spelling(a[-1]) != _spelling(b[-1]):
        return False
    first_a, first_b = a[0], b[0]
    if len(first_a) < 2 or len(first_b) < 2:
        return False
    if not _same_first_name(first_a, first_b):
        return False
    middle_a, middle_b = a[1:-1], b[1:-1]              # "A. B. Rao" and "A. K. Rao" are two people
    return not (middle_a and middle_b and middle_a[0][0] != middle_b[0][0])


def _fields(author: dict) -> set[str]:
    return {((t.get("field") or {}).get("display_name") or "") for t in author.get("topics") or []} - {""}


def pick_author(name: str, authors: list[dict]) -> dict | None:
    """The one author record that is clearly this professor, or None."""
    matches = sorted((a for a in authors if same_name(name, a.get("display_name", "")) and a.get("topics")),
                     key=lambda a: -(a.get("works_count") or 0))
    if not matches:
        return None
    best = matches[0]
    for other in matches[1:]:          # one person can have several records, but then the fields agree
        if (other.get("works_count") or 0) > 0.25 * (best.get("works_count") or 0) and \
                not _fields(best) & _fields(other):
            return None
    return best


class OpenAlex:
    def __init__(self, cache: JsonCache, timeout: float = 20):
        self.cache = cache
        self.timeout = timeout
        self.api_key = (os.getenv("OPENALEX_API_KEY") or "").strip()     # optional: more requests per day
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "ResearchOutreachPipeline/2.0"
        self.calls = 0

    def _get(self, path: str, **params) -> list[dict]:
        key = sha256("openalex", path, repr(sorted(params.items())))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if self.api_key:
            params["api_key"] = self.api_key
        try:
            self.calls += 1
            resp = self.session.get(f"{API}/{path}", params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise OpenAlexLimit(f"OpenAlex could not be reached ({type(exc).__name__})") from exc
        if resp.status_code in (401, 403, 409, 429):
            raise OpenAlexLimit("the free OpenAlex allowance for today is used up")
        if resp.status_code != 200:
            raise OpenAlexLimit(f"OpenAlex answered with HTTP {resp.status_code}")
        results = resp.json().get("results") or []
        self.cache.set(key, results)
        return results

    def institution_id(self, site: str, name: str) -> str:
        """OpenAlex id of the university that owns this website ('' if not found)."""
        for query in clean_list([name if "." not in name else "", site.split(".")[0]]):
            for inst in self._get("institutions", search=query, select="id,display_name,homepage_url",
                                  **{"per-page": 10}):
                if inst.get("homepage_url") and registered_domain(inst["homepage_url"]) == site:
                    return inst["id"].rsplit("/", 1)[-1]
        return ""

    def _authors(self, institution: str, search: str) -> list[dict]:
        return self._get("authors", select="id,display_name,works_count,topics", sort="works_count:desc",
                         filter=f"affiliations.institution.id:{institution},display_name.search:{search}",
                         **{"per-page": 200})

    def find_authors(self, institution: str, names: list[str]) -> dict[str, dict]:
        """name -> author record. Many last names are asked in one request to save the free allowance."""
        found: dict[str, dict] = {}
        usable = [n for n in names if len(name_tokens(n)) >= 2]
        for group in chunks(usable, 10):
            last_names = sorted({form for n in group for form in _search_forms(name_tokens(n)[-1])})
            authors = self._authors(institution, "|".join(last_names))
            for name in group:
                pool = authors
                if len(authors) >= 200 and pick_author(name, authors) is None:
                    pool = self._authors(institution, " ".join((name_tokens(name)[0], name_tokens(name)[-1])))
                author = pick_author(name, pool)
                if author:
                    found[name] = author
        return found

    def recent_titles(self, author_id: str, count: int = 6) -> list[str]:
        works = self._get("works", filter=f"authorships.author.id:{author_id.rsplit('/', 1)[-1]}",
                          sort="publication_date:desc", select="id,display_name", **{"per-page": count})
        return clean_list([re.sub(r"<[^>]+>", "", w.get("display_name") or "") for w in works],
                          max_items=count, max_len=300)


def needs_more_info(prof: Professor) -> bool:
    """No research text at all, or only one or two short phrases."""
    return not prof.research_summary and len(prof.research_interests) < 3


def add_publication_info(professors: list[Professor], site: str, institution: str, cache: JsonCache,
                         client: OpenAlex | None = None) -> int:
    """Fill in research topics for professors whose pages say little. Returns how many were helped."""
    todo = [p for p in professors if needs_more_info(p)]
    if not todo:
        return 0
    client = client or OpenAlex(cache)
    helped = 0
    try:
        inst = client.institution_id(site, institution)
        if not inst:
            log.info("      %s was not found in OpenAlex, so papers could not be checked.", site)
            return 0
        authors = client.find_authors(inst, [p.name for p in todo])
        for prof in todo:
            author = authors.get(prof.name)
            if author is None:
                continue
            titles = client.recent_titles(author["id"])
            topics = [t.get("display_name", "") for t in author["topics"][:5]]
            on_website = prof.has_research_info()
            prof.research_interests = clean_list(prof.research_interests + topics, max_items=12)
            if titles:
                prof.research_summary = "Newest papers: " + truncate("; ".join(titles), 700)
            prof.research_source = ("University website + " if on_website else "") + \
                f"{SOURCE_NAME}: {author['id']}"
            helped += 1
    except OpenAlexLimit as exc:
        log.warning("   ! Looking up papers stopped: %s. Finished lookups are saved. A free key from "
                    "openalex.org (OPENALEX_API_KEY in .env) allows more per day.", exc)
    return helped
