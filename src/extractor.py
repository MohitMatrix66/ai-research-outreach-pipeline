"""Turn faculty web pages into structured professor records.

Directory page  -> list of people (name, designation, email, research areas, profile link)
Profile pages   -> details for each person (fetched, then read by Gemini in batches)
Both merged     -> one Professor record per person, duplicates combined.

Gemini does the reading because every university lays out its pages differently. Its answers are
checked against the page ("hallucination guards"): a name must appear in the page text, an email
must be one actually found on the page, and links come from numbered markers, never typed URLs.
Rule-based extraction (html_tools) is the backup when Gemini is unavailable.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from tqdm import tqdm

from .crawler import ListingPage, normalize_url
from .emails import best_email_for_name, extract_emails, is_generic_email, normalize_email
from .fetcher import Page
from .html_tools import (DESIGNATION_RE, STAFF_RE, LinkMap, clean_soup, element_text, find_designation, find_person_entries,
                         find_research_text, guess_department, guess_institution, is_prose, main_content,
                         make_soup, page_title, split_phrases)
from .llm_client import LLMError, QuotaExhaustedError
from .prompts import (LISTING_PROMPT, LISTING_SYSTEM, PROFILE_EXTRACT_PROMPT, PROFILE_EXTRACT_SYSTEM,
                      PROFILE_PAGE_BLOCK, PROMPT_VERSION)
from .publications import person_key
from .schemas import ListingExtraction, ProfileBatch, ProfileExtraction, Professor
from .utils import (chunks, clean_list, clean_person_name, looks_like_person_name, name_appears_in, sha256,
                    truncate)

log = logging.getLogger(__name__)


@dataclass
class DirectoryEntry:
    name: str
    designation: str = ""
    email: str = ""
    research_areas: list[str] = field(default_factory=list)
    profile_url: str = ""
    source_url: str = ""
    department: str = ""
    institution: str = ""


@dataclass
class ProfilePage:
    url: str
    final_url: str
    soup: BeautifulSoup          # cleaned soup (no scripts/menus)
    text: str                    # readable text sent to Gemini (trimmed)
    emails: list[str]            # personal emails found on the page
    title: str
    research_hint: str = ""      # text under a "Research interests" heading, if found


def split_text(text: str, max_chars: int) -> list[str]:
    """Split long page text at line breaks into pieces of at most max_chars."""
    if len(text) <= max_chars:
        return [text]
    pieces, current = [], ""
    for line in text.split("\n"):
        if len(current) + len(line) + 1 > max_chars and current:
            pieces.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        pieces.append(current)
    return pieces


# --------------------------------------------------------------------------- repeated menus
def _line_key(line: str) -> str:
    return re.sub(r"\[L\d+\]", "", line).strip().lower()


def _shared_run(pages: list[list[str]]) -> list[int]:
    """For each page: how many of its first lines are exactly the start of at least 3 pages."""
    counts: Counter = Counter()
    for lines in pages:
        key = ""
        for line in lines:
            key = sha256(key, line)
            counts[key] += 1
    runs = []
    for lines in pages:
        key, run = "", 0
        for line in lines:
            key = sha256(key, line)
            if counts[key] < 3:
                break
            run += 1
        runs.append(run)
    return runs


def strip_menus(texts: list[str]) -> list[str]:
    """Remove the menu and footer that pages of one website have in common.

    A menu is a block of 3 or more lines that starts at least 3 pages in exactly the same way. A footer
    is the same at the end (5 or more lines). Everything between them stays untouched, and a footer
    never reaches up to a job title or an email address."""
    split = [[line for line in t.split("\n") if line.strip()] for t in texts]
    keys = [[_line_key(line) for line in lines] for lines in split]
    tops, ends = _shared_run(keys), _shared_run([k[::-1] for k in keys])
    result = []
    for text, lines, top, end in zip(texts, split, tops, ends):
        top = top if top >= 3 else 0
        for i in range(end):
            line = lines[len(lines) - 1 - i]
            if "@" in line or DESIGNATION_RE.search(line):
                end = i
                break
        end = end if end >= 5 else 0
        kept = lines[top:len(lines) - end]
        result.append("\n".join(kept) if kept and (top or end) else text)
    return result


# --------------------------------------------------------------------------- directory pages
def _listing_text(lp: ListingPage) -> tuple[str, LinkMap]:
    links = LinkMap()
    cleaned = clean_soup(lp.soup)
    return element_text(cleaned.body or cleaned, lp.page.final_url, links), links


def listing_texts(listings: list[ListingPage]) -> list[str]:
    """The text of every directory page, without the menus they share."""
    return strip_menus([_listing_text(lp)[0] for lp in listings])


def entries_from_professor_links(found: list[dict]) -> list[DirectoryEntry]:
    """Professors the crawler saw as cards. Read with rules, so this costs no Gemini tokens."""
    return [DirectoryEntry(name=e["name"], designation=e["designation"], email=e["email"],
                           research_areas=e["research_areas"], profile_url=e["profile_url"],
                           source_url=e["source_url"], department=guess_department(e["source_title"]),
                           institution=guess_institution(e["source_title"])) for e in found]


def extract_directory(lp: ListingPage, llm, max_chars: int = 30000,
                      text: str | None = None) -> list[DirectoryEntry]:
    url = lp.page.final_url
    institution_guess = guess_institution(lp.title)
    department_guess = guess_department(lp.title)

    if llm is None:
        return [DirectoryEntry(name=e["name"], designation=e["designation"], email=e["email"],
                               research_areas=e["research_areas"], profile_url=e["profile_url"],
                               source_url=url, department=department_guess, institution=institution_guess)
                for e in find_person_entries(lp.soup, url) if not e.get("is_staff")]

    page_emails = extract_emails(lp.soup)
    full_text, links = _listing_text(lp)
    text = full_text if text is None else text
    entries: list[DirectoryEntry] = []

    def read_piece(piece: str) -> None:
        prompt = LISTING_PROMPT.format(url=url, title=lp.title or "-", text=piece)
        key = sha256(PROMPT_VERSION, "listing", url, piece)
        try:
            result = llm.generate_json(prompt, ListingExtraction, system=LISTING_SYSTEM, cache_key=key)
        except QuotaExhaustedError:
            raise
        except LLMError:
            halves = split_text(piece, len(piece) // 2 + 1)   # very long answers can get cut off:
            if len(piece) < 8000 or len(halves) < 2:           # retry with smaller pieces
                raise
            for half in halves:
                read_piece(half)
            return
        for item in result.faculty:
            name = clean_person_name(item.name)
            if not name or not name_appears_in(name, piece):
                log.debug("dropped invented or unclear name %r on %s", item.name, url)
                continue
            email = normalize_email(item.email)
            if email and email not in page_emails:
                email = ""                     # not on the page: do not trust it
            if not email:
                email = best_email_for_name(page_emails, name, allow_single=False)
            profile_url = links.get(item.profile_link_id) if item.profile_link_id else ""
            if profile_url and normalize_url(profile_url) == normalize_url(url):
                profile_url = ""
            entries.append(DirectoryEntry(
                name=name, designation=item.designation.strip(), email=email,
                research_areas=clean_list(item.research_areas, max_items=12), profile_url=profile_url,
                source_url=url,
                department=item.department.strip() or result.page_department.strip() or department_guess,
                institution=result.page_institution.strip() or institution_guess))

    try:
        for piece in split_text(text, max_chars):
            read_piece(piece)
    except QuotaExhaustedError:
        log.warning("   ! Gemini quota used up while reading %s; using rule-based extraction.", url)
        return extract_directory(lp, None, max_chars)
    except LLMError as exc:
        log.warning("   ! Gemini could not read %s (%s); using rule-based extraction.", url, exc)
        return extract_directory(lp, None, max_chars)
    return entries


def _different_people(a, b) -> bool:
    """Same name, but clearly two persons: other department AND other email or profile page.

    Two profile pages count only if they sit side by side (/people/1 and /people/2). One person often
    has a page on the main website and another one on an older website or a lab website."""
    if a.email and a.email == b.email:
        return False
    if not (a.department and b.department) or a.department.lower() == b.department.lower():
        return False
    if a.email and b.email:
        return True
    url_a, url_b = normalize_url(a.profile_url or ""), normalize_url(b.profile_url or "")
    return bool(a.profile_url and b.profile_url) and url_a != url_b and \
        url_a.rsplit("/", 1)[0] == url_b.rsplit("/", 1)[0]


def dedupe_entries(entries: list[DirectoryEntry]) -> list[DirectoryEntry]:
    """Same person listed twice (e.g. on two directory pages) -> one entry with combined info."""
    merged: dict[str, DirectoryEntry] = {}
    for e in entries:
        name_key = "name:" + person_key(e.name)
        owner = merged.get(normalize_url(e.profile_url)) if e.profile_url else None
        if owner is not None and not _same_person(owner.name, e.name):
            e.profile_url = ""                 # this page already belongs to somebody else: wrong link
        key = normalize_url(e.profile_url) if e.profile_url else name_key
        existing = merged.get(key) or merged.get(name_key)
        if existing is not None and _different_people(existing, e):
            existing = None
        if existing is None:
            merged[key] = e
            merged.setdefault(name_key, e)
            continue
        existing.designation = existing.designation or e.designation
        existing.email = existing.email or e.email
        existing.profile_url = existing.profile_url or e.profile_url
        existing.department = existing.department or e.department
        existing.research_areas = clean_list(existing.research_areas + e.research_areas, max_items=12)
    unique, seen = [], set()
    for e in merged.values():
        if id(e) not in seen:
            seen.add(id(e))
            unique.append(e)
    return unique


# --------------------------------------------------------------------------- profile pages
def prepare_profile_page(page: Page, max_chars: int = 6000) -> ProfilePage:
    return _trim(_read_profile_page(page), max_chars)


def prepare_profile_pages(pages: list[Page], max_chars: int = 6000) -> list[ProfilePage]:
    """Like prepare_profile_page, but also removes the menu that all pages of a website share.
    On some websites the menu is most of the text, and Gemini would be paid to read it every time."""
    read = [_read_profile_page(p) for p in pages]
    by_site: dict[str, list[ProfilePage]] = {}
    for pp in read:
        by_site.setdefault(urlparse(pp.final_url).netloc, []).append(pp)
    for group in by_site.values():
        hints = Counter(pp.research_hint for pp in group if pp.research_hint)
        for pp, text in zip(group, strip_menus([pp.text for pp in group])):
            pp.text = text
            if hints[pp.research_hint] >= 3:           # the same "research" text on 3+ pages is a menu
                pp.research_hint = ""
    return [_trim(pp, max_chars) for pp in read]


def _read_profile_page(page: Page) -> ProfilePage:
    soup = make_soup(page.html)
    cleaned = clean_soup(soup)
    return ProfilePage(url=page.url, final_url=page.final_url, soup=cleaned,
                       text=element_text(main_content(cleaned)),
                       emails=[e for e in extract_emails(soup) if not is_generic_email(e)],
                       title=page_title(soup), research_hint=find_research_text(cleaned))


def _trim(pp: ProfilePage, max_chars: int) -> ProfilePage:
    text, research = pp.text, pp.research_hint
    if len(text) > max_chars:
        head = truncate(text, max_chars - (min(len(research), 1500) + 40 if research else 0))
        if research and research[:120] not in head:
            text = head + "\n...\nRESEARCH SECTION: " + truncate(research, 1500)
        else:
            text = head
    pp.text = text
    return pp


def heuristic_profile(pp: ProfilePage, page_id: int = 0) -> ProfileExtraction:
    """Rule-based reading of a profile page (no API)."""
    name = ""
    for tag in ("h1", "h2", "h3"):
        for heading in pp.soup.find_all(tag):
            text = heading.get_text(" ", strip=True)
            if looks_like_person_name(text):
                name = clean_person_name(text)
                break
        if name:
            break
    if not name and pp.title:
        first = re.split(r"\s[|\-–—:]\s|\|", pp.title)[0]
        if looks_like_person_name(first):
            name = clean_person_name(first)
    head = pp.text[:2500]
    designation = find_designation(head)
    hint = pp.research_hint or ""
    prose = is_prose(hint)
    interests = [] if prose else split_phrases(hint)
    summary = truncate(hint, 500) if prose else ""
    staff = bool(STAFF_RE.search(head)) and not designation
    return ProfileExtraction(
        page_id=page_id, is_faculty=bool(name) and not staff and bool(designation or interests or summary),
        name=name, designation=designation, department=guess_department(pp.title),
        institution=guess_institution(pp.title), email=best_email_for_name(pp.emails, name),
        research_interests=interests, research_summary=summary)


def _guard_profile(result: ProfileExtraction, pp: ProfilePage) -> ProfileExtraction:
    """Check Gemini's answer against the page itself."""
    r = result.model_copy()
    name = clean_person_name(r.name)
    if name and not name_appears_in(name, pp.text + " " + pp.title):
        name = heuristic_profile(pp).name or ""
    r.name = name
    email = normalize_email(r.email)
    if email not in pp.emails:
        email = best_email_for_name(pp.emails, name)
    r.email = email
    r.designation = r.designation.strip()
    r.department = r.department.strip()
    r.institution = r.institution.strip()
    r.research_interests = clean_list(r.research_interests, max_items=12)
    r.research_summary = r.research_summary.strip()
    return r


def extract_profiles(pages: list[ProfilePage], llm, batch_size: int = 4) -> dict[str, ProfileExtraction]:
    """url -> ProfileExtraction for every page."""
    results: dict[str, ProfileExtraction] = {}
    if llm is None:
        return {p.url: heuristic_profile(p) for p in pages}

    pending: list[tuple[ProfilePage, str]] = []
    for p in pages:
        key = sha256(PROMPT_VERSION, "profile-page", p.final_url, p.text, ",".join(p.emails))
        cached = llm.cache.get(key)
        if cached is not None:
            try:
                results[p.url] = _guard_profile(ProfileExtraction.model_validate(cached), p)
                continue
            except Exception:
                pass
        pending.append((p, key))

    progress = tqdm(total=len(pending), desc="   Gemini reading profiles", unit="page", leave=False, disable=None)
    quota_gone = False
    for batch in chunks(pending, batch_size):
        if not quota_gone:
            try:
                _extract_profile_batch(batch, llm, results)
            except QuotaExhaustedError:
                quota_gone = True
                log.warning("   ! Gemini daily quota used up; reading the remaining pages with rules.")
        if quota_gone:
            for p, _ in batch:
                results.setdefault(p.url, heuristic_profile(p))
        progress.update(len(batch))
    progress.close()
    return results


def _extract_profile_batch(batch: list[tuple[ProfilePage, str]], llm, results: dict) -> None:
    blocks = "\n".join(
        PROFILE_PAGE_BLOCK.format(page_id=i, url=p.final_url, emails=", ".join(p.emails) or "(none found)",
                                  text=p.text)
        for i, (p, _) in enumerate(batch, start=1))
    prompt = PROFILE_EXTRACT_PROMPT.format(count=len(batch), pages=blocks)
    try:
        answer = llm.generate_json(prompt, ProfileBatch, system=PROFILE_EXTRACT_SYSTEM)
    except QuotaExhaustedError:
        raise
    except LLMError as exc:
        if len(batch) > 1:                       # split the batch and try the halves
            middle = len(batch) // 2
            _extract_profile_batch(batch[:middle], llm, results)
            _extract_profile_batch(batch[middle:], llm, results)
            return
        page = batch[0][0]
        log.debug("Gemini failed on %s (%s); using rules", page.url, exc)
        results[page.url] = heuristic_profile(page)
        return

    by_id = {r.page_id: r for r in answer.results}
    missing = []
    for i, (page, key) in enumerate(batch, start=1):
        r = by_id.get(i)
        if r is None:
            missing.append((page, key))
            continue
        llm.cache.set(key, r.model_dump())
        results[page.url] = _guard_profile(r, page)
    if missing and len(missing) < len(batch):
        for item in missing:
            _extract_profile_batch([item], llm, results)
    else:
        for page, _ in missing:
            results[page.url] = heuristic_profile(page)


# --------------------------------------------------------------------------- merge
def _same_person(a: str, b: str) -> bool:
    ta = {t.strip(".").lower() for t in a.split() if len(t.strip(".")) >= 3}
    tb = {t.strip(".").lower() for t in b.split() if len(t.strip(".")) >= 3}
    return bool(ta & tb)


def build_professors(entries: list[DirectoryEntry], profiles: dict[str, ProfileExtraction],
                     fallback_institution: str = "") -> list[Professor]:
    by_name: dict[str, Professor] = {}
    by_email: dict[str, Professor] = {}
    ordered: list[Professor] = []

    for e in entries:
        p = profiles.get(e.profile_url) if e.profile_url else None
        same = p is not None and bool(p.name) and _same_person(p.name, e.name)
        if p is not None and not p.is_faculty and same and not e.designation:
            continue                                 # the page shows this person is not faculty
        use = p if (p is not None and (p.is_faculty or same)) else None
        prof = Professor(
            name=e.name,
            designation=(use.designation if use and use.designation else e.designation),
            department=(use.department if use and use.department else e.department),
            institution=(use.institution if use and use.institution else e.institution) or fallback_institution,
            email=(use.email if use and use.email else e.email),
            research_interests=clean_list((use.research_interests if use else []) + e.research_areas, max_items=12),
            research_summary=(use.research_summary if use else ""),
            profile_url=e.profile_url,
            source_url=e.source_url,
        )
        if prof.has_research_info():
            prof.research_source = "University website"
        name_key = person_key(prof.name)
        existing = by_name.get(name_key) or (by_email.get(prof.email) if prof.email else None)
        if existing is not None and _different_people(existing, prof):
            existing = None
        if existing is None:
            ordered.append(prof)
            by_name[name_key] = prof
            if prof.email:
                by_email[prof.email] = prof
            continue
        for attr in ("designation", "department", "institution", "email", "research_summary", "profile_url"):
            if not getattr(existing, attr):
                setattr(existing, attr, getattr(prof, attr))
        existing.research_source = existing.research_source or prof.research_source
        existing.research_interests = clean_list(existing.research_interests + prof.research_interests, max_items=12)
        if existing.email:
            by_email[existing.email] = existing
    return ordered
