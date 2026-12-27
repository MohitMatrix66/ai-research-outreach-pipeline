"""Find the faculty directory pages on a university website.

* If the link you give is already a faculty list, it is used directly (plus its next pages).
* Otherwise (a university or department home page) the crawler explores the same website,
  following the most promising links first ("Faculty", "People", departments that match your
  research), until it finds directory pages or runs out of its page budget.
* With crawler.target_people set (e.g. 300) it keeps searching the whole website, also when the
  link is already a faculty list, until it has seen that many people or used its page budget.
* On every page it opens, it also notes professors shown as cards (see find_professor_links).
"""

from __future__ import annotations

import heapq
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

import tldextract
from bs4 import BeautifulSoup

from .fetcher import Fetcher, Page
from .html_tools import (find_person_entries, find_professor_links, is_web_url, looks_like_profile_url,
                         make_soup, page_title)

log = logging.getLogger(__name__)

# Uses the public-suffix list bundled with tldextract: no network access needed.
_TLD = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

LINK_WEIGHTS = {
    "faculty": 10, "faculties": 10, "professors": 8, "professor": 6, "people": 8, "directory": 7,
    "academic-staff": 7, "our-team": 5, "members": 4, "staff": 3, "team": 3, "departments": 6,
    "department": 4, "dept": 4, "depts": 4, "schools": 4, "school": 3, "centres": 3, "centers": 3,
    "centre": 2, "center": 2, "academics": 3, "academic": 2, "engineering": 2, "sciences": 1,
    "science": 1, "research": 2, "groups": 2, "labs": 2, "lab": 1, "units": 2, "divisions": 2,
    "programs": 1, "programmes": 1,
    "news": -6, "event": -6, "events": -6, "admission": -6, "admissions": -6, "alumni": -5,
    "tender": -8, "tenders": -8, "career": -5, "careers": -5, "job": -5, "jobs": -5,
    "recruitment": -6, "vacancy": -6, "login": -8, "signin": -8, "calendar": -5, "gallery": -6,
    "photos": -5, "videos": -5, "notice": -5, "notices": -5, "circular": -5, "circulars": -5,
    "press": -4, "media": -4, "fee": -6, "fees": -6, "hostel": -6, "placement": -5,
    "placements": -5, "library": -4, "students": -3, "student": -3, "syllabus": -5,
    "timetable": -5, "rti": -6, "donate": -6, "giving": -5, "shop": -6, "blog": -3,
    "sitemap": -4, "privacy": -6, "cookie": -6, "facebook": -10, "twitter": -10, "x.com": -10,
    "linkedin": -10, "youtube": -10, "instagram": -10, "whatsapp": -10, "convocation": -5,
    "defenses": -8, "defences": -8, "defense": -8, "defence": -8, "thesis": -8, "theses": -8,
    "dissertations": -8, "patents": -8, "sports": -4, "canteen": -6, "transport": -5, "tour": -4, "apply": -5,
}
_LISTING_WORDS = re.compile(r"faculty|people|professors|directory|our team|academic staff", re.I)
_NEXT_WORDS = {"next", "next page", "next ›", "next »", "›", "»", ">", "older", "more results",
               "next>", "next >>", ">>"}


def registered_domain(url: str) -> str:
    """'https://me.iitb.ac.in/x' -> 'iitb.ac.in' so all sub-sites of a university count as one site."""
    host = (urlparse(url).hostname or "").lower()
    if host == "localhost" or re.fullmatch(r"[\d.]+", host):
        return host
    ext = _TLD(host)
    return getattr(ext, "top_domain_under_public_suffix", "") or ext.registered_domain or host


def normalize_url(url: str) -> str:
    """Key used to avoid visiting the same page twice."""
    parsed = urlparse(url.split("#")[0])
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}" + (f"?{parsed.query}" if parsed.query else "")


def score_link(url: str, anchor: str, boost_terms: list[str]) -> float:
    """How promising a link looks for finding faculty pages (higher = visit sooner)."""
    path = urlparse(url).path.lower()
    host = (urlparse(url).hostname or "").lower()
    sub_site = host[: -len(registered_domain(url))].replace(".", " ")     # "events" in events.x.edu
    text = f"{sub_site} {path} {anchor.lower()}"
    tokens = set(re.findall(r"[a-z][a-z\-\.]+", text.replace("_", "-")))
    tokens |= set(re.findall(r"[a-z]+", text))
    score = float(sum(w for word, w in LINK_WEIGHTS.items() if word in tokens))
    anchor_low = anchor.lower()
    for term in boost_terms:
        term_low = term.lower()
        if len(term_low) >= 4 and (term_low in anchor_low or term_low.replace(" ", "-") in path):
            score += 6
    return score


@dataclass
class ListingPage:
    page: Page
    soup: BeautifulSoup
    title: str
    people_found: int


@dataclass
class CrawlReport:
    pages_visited: int = 0
    listing_pages: int = 0
    start_was_listing: bool = False
    # professors seen as cards: profile URL -> {name, designation, ..., source_url, source_title}
    professor_links: dict[str, dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Crawler:
    def __init__(self, fetcher: Fetcher, crawler_cfg: dict):
        self.fetcher = fetcher
        self.max_pages = int(crawler_cfg.get("max_discovery_pages", 80))
        self.max_depth = int(crawler_cfg.get("max_depth", 3))
        self.max_listing_pages = int(crawler_cfg.get("max_listing_pages", 30))
        self.target_people = int(crawler_cfg.get("target_people", 0) or 0)
        self.give_up_after = int(crawler_cfg.get("give_up_after", 60) or 0)
        self.min_people = 4

    # ------------------------------------------------------------------ page classification
    def _people(self, soup: BeautifulSoup, url: str) -> list[dict]:
        """People with some proof they are faculty. A name alone is not enough: menu links such as
        "Anti Ragging" or "Time Table" also look like names."""
        return [e for e in find_person_entries(soup, url) if not e.get("is_staff") and (
            e["designation"] or e["email"] or e["research_areas"] or looks_like_profile_url(e["profile_url"]))]

    def _people_count(self, soup: BeautifulSoup, url: str) -> int:
        return len(self._people(soup, url))

    def _is_listing(self, soup: BeautifulSoup, url: str, title: str) -> tuple[bool, int]:
        people = self._people_count(soup, url)
        keyword = bool(_LISTING_WORDS.search(f"{url} {title}"))
        return people >= self.min_people or (keyword and people >= 2), people

    @staticmethod
    def _links(soup: BeautifulSoup, base_url: str) -> list[tuple[str, str]]:
        out, seen = [], set()
        for a in soup.find_all("a", href=True):
            href = str(a["href"]).strip()
            if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
                continue
            url = urljoin(base_url, href).split("#")[0]
            if not is_web_url(url) or url in seen:
                continue
            seen.add(url)
            out.append((url, a.get_text(" ", strip=True)))
        return out

    def pagination_links(self, soup: BeautifulSoup, page_url: str) -> list[str]:
        """'Next' pages, numbered pages and A-Z tabs of a faculty directory."""
        found: list[str] = []
        base_path = urlparse(page_url).path.rsplit("/", 1)[0]
        link_tag = soup.find("link", rel=lambda v: v and "next" in v)
        if link_tag and link_tag.get("href"):
            found.append(urljoin(page_url, link_tag["href"]))
        for a in soup.find_all("a", href=True):
            text = a.get_text(" ", strip=True).lower()
            url = urljoin(page_url, str(a["href"])).split("#")[0]
            if not is_web_url(url) or urlparse(url).netloc != urlparse(page_url).netloc:
                continue
            rel = " ".join(a.get("rel", []) or [])
            paged_url = re.search(r"([?&](page|pg|p|paged|start|offset|pageno|letter|alpha|char)=\w+)|"
                                  r"/page/\d+", url, re.I)
            same_area = urlparse(url).path.rsplit("/", 1)[0] == base_path
            if text in _NEXT_WORDS or "next" in rel:
                found.append(url)
            elif re.fullmatch(r"\d{1,3}", text) and (paged_url or same_area):
                found.append(url)
            elif re.fullmatch(r"[a-z]", text) and paged_url:
                found.append(url)
        out, seen = [], {normalize_url(page_url)}
        for url in found:
            key = normalize_url(url)
            if key not in seen:
                seen.add(key)
                out.append(url)
        return out

    # ------------------------------------------------------------------ main entry point
    def discover(self, start_url: str, boost_terms: list[str] | None = None) -> tuple[list[ListingPage], CrawlReport]:
        boost_terms = [t for t in (boost_terms or []) if t]
        report = CrawlReport()
        start = self.fetcher.fetch(start_url)
        if start is None and start_url.startswith("https://"):
            start = self.fetcher.fetch("http://" + start_url[len("https://"):])   # some sites are http-only
            if start is not None:
                report.notes.append("https:// failed, used http://")
        if start is None:
            raise RuntimeError(
                f"Could not open {start_url}. Check the address in your browser. If it opens there, "
                "the site may block automated tools or need JavaScript (see Troubleshooting in README.md).")
        report.pages_visited = 1
        site = registered_domain(start.final_url)

        listings: list[ListingPage] = []
        listing_keys: set[str] = set()
        visited = {normalize_url(start_url), normalize_url(start.final_url)}
        heap: list[tuple[float, int, str, int]] = []   # (-priority, order, url, depth)
        counter = 0
        pagination_queue: list[str] = []
        people_seen: set[str] = set()                  # names, only used to know when to stop
        english_site = bool(re.match(r"/en(/|$)", urlparse(start.final_url).path))

        def already_read_in_english(url: str) -> bool:
            """/center/ai is only the other-language copy of /en/center/ai."""
            parsed = urlparse(url)
            if not english_site or re.match(r"/en(/|$)", parsed.path):
                return False
            key = normalize_url(parsed._replace(path="/en" + parsed.path).geturl())
            return key in visited or key in report.professor_links

        def note_professors(soup: BeautifulSoup, base: str, title: str) -> None:
            for e in find_professor_links(soup, base):
                key = normalize_url(e["profile_url"])
                if registered_domain(e["profile_url"]) == site and key not in report.professor_links:
                    report.professor_links[key] = {**e, "source_url": base, "source_title": title}
                    people_seen.add(e["name"].lower())

        def add_listing(page: Page, soup: BeautifulSoup, title: str, people: int) -> None:
            key = normalize_url(page.final_url)
            if key in listing_keys or len(listings) >= self.max_listing_pages:
                return
            listing_keys.add(key)
            listings.append(ListingPage(page=page, soup=soup, title=title, people_found=people))
            people_seen.update(e["name"].lower() for e in self._people(soup, page.final_url))
            for nxt in self.pagination_links(soup, page.final_url):
                if normalize_url(nxt) not in visited:
                    pagination_queue.append(nxt)

        def push_links(soup: BeautifulSoup, base: str, depth: int, only_strong: bool = False) -> None:
            nonlocal counter
            if depth >= self.max_depth:
                return
            for url, anchor in self._links(soup, base):
                if registered_domain(url) != site or normalize_url(url) in visited:
                    continue
                if normalize_url(url) in report.professor_links:
                    continue                           # one person's page: read later, not searched
                s = score_link(url, anchor, boost_terms)
                if s >= 0 and english_site and not re.match(r"/en(/|$)", urlparse(url).path):
                    s = max(0.0, s - 6)                # other-language copies of the same pages come last
                if s < 0 or (only_strong and s < 8):
                    continue
                counter += 1
                heapq.heappush(heap, (-(s - 0.5 * (depth + 1)), counter, url, depth + 1))

        def handle(page: Page, depth: int) -> None:
            soup = make_soup(page.html)
            title = page_title(soup)
            note_professors(soup, page.final_url, title)
            is_listing, people = self._is_listing(soup, page.final_url, title)
            if is_listing:
                add_listing(page, soup, title, people)
                push_links(soup, page.final_url, depth, only_strong=not self.target_people)  # "All faculty"
            else:
                push_links(soup, page.final_url, depth)

        start_soup = make_soup(start.html)
        start_title = page_title(start_soup)
        note_professors(start_soup, start.final_url, start_title)
        is_listing, people = self._is_listing(start_soup, start.final_url, start_title)
        cards = len(report.professor_links)
        if not is_listing and cards >= (2 if _LISTING_WORDS.search(f"{start.final_url} {start_title}")
                                        else self.min_people):
            is_listing, people = True, cards           # you gave a page of professor cards
        if is_listing:
            report.start_was_listing = True
            add_listing(start, start_soup, start_title, people)
        if self.target_people or not is_listing:
            push_links(start_soup, start.final_url, 0)

        last_count, last_news = len(people_seen), report.pages_visited
        while report.pages_visited < self.max_pages and len(listings) < self.max_listing_pages:
            if len(people_seen) > last_count:
                last_count, last_news = len(people_seen), report.pages_visited
            elif self.target_people and people_seen and self.give_up_after and \
                    report.pages_visited - last_news >= self.give_up_after:
                break                                  # the rest of the website brings nobody new
            if pagination_queue:                       # next pages of a directory come first
                url, depth, is_next_page = pagination_queue.pop(0), self.max_depth, True
            elif self.target_people and len(people_seen) >= self.target_people:
                break                                  # enough people found
            elif heap and (self.target_people or not report.start_was_listing):
                _, _, url, depth = heapq.heappop(heap)
                is_next_page = False
                if normalize_url(url) in report.professor_links or already_read_in_english(url):
                    continue
            else:
                break
            key = normalize_url(url)
            if key in visited:
                continue
            visited.add(key)
            page = self.fetcher.fetch(url)
            report.pages_visited += 1
            if page is None:
                continue
            visited.add(normalize_url(page.final_url))
            if is_next_page:
                soup = make_soup(page.html)
                title = page_title(soup)
                note_professors(soup, page.final_url, title)
                ok, people = self._is_listing(soup, page.final_url, title)
                if ok or people >= 1:                  # the last page may list only a few people
                    add_listing(page, soup, title, people)
                continue
            handle(page, depth)
            log.debug("visited %s (directory pages so far: %d, people: %d)", url, len(listings), len(people_seen))

        report.listing_pages = len(listings)
        return listings, report
