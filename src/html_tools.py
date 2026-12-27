"""HTML helpers built on BeautifulSoup.

* clean_soup / main_content: drop scripts, menus and footers so only real content remains.
* element_text: readable text for the LLM. Links become numbered markers like "[L12]", so the
  model can tell us which link belongs to which professor without us guessing.
* find_person_entries / find_research_text: rule-based extraction. Used when running without
  the LLM, and to recognise which pages are faculty directories.
"""

from __future__ import annotations

import re
from urllib.parse import unquote, urljoin, urlparse

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .emails import best_email_for_name, decode_protected_emails, extract_emails
from .utils import clean_list, clean_person_name, looks_like_person_name, normalize_ws

BLOCK_TAGS = {
    "p", "div", "section", "article", "header", "footer", "aside", "main", "li", "ul", "ol", "dl",
    "dt", "dd", "table", "tr", "thead", "tbody", "tfoot", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "pre", "figure", "figcaption", "address", "nav", "form", "fieldset", "hr", "center",
}
CELL_TAGS = {"td", "th"}
# NOTE: <form> is NOT removed: many ASP.NET university sites wrap the whole page in one form.
NOISE_TAGS = ["script", "style", "noscript", "svg", "iframe", "nav", "footer", "button", "select",
              "input", "textarea", "template", "canvas", "object", "embed", "video", "audio", "map"]

SKIP_EXTENSIONS = re.compile(
    r"\.(pdf|docx?|pptx?|xlsx?|csv|zip|rar|7z|gz|tgz|tar|jpe?g|png|gif|svg|webp|bmp|ico|tiff?|"
    r"mp[34]|m4a|avi|mov|wmv|mkv|webm|wav|ics|xml|json|rss|atom|css|js|exe|dmg|apk|ps|eps|tex|bib)$",
    re.I)

PROFILE_LINK_TEXT = {
    "view profile", "profile", "more", "read more", "details", "know more", "view details",
    "homepage", "home page", "website", "personal page", "personal website", "web page", "webpage",
    "view", "bio", "more info", "more details", "full profile", "faculty profile", "detail",
    "view more", "lab", "lab website", "group website", "visit", "visit website", "learn more",
}
_BLOCK_HINT = re.compile(
    r"card|member|person|people|faculty|profile|staff|team|item|views-row|entry|listing|teaser|tile|"
    r"vcard|bio|box", re.I)

DESIGNATION_RE = re.compile(
    r"\b(?:(?:Distinguished|Institute|Chair|Senior|Principal|Honorary|Visiting|Adjunct|Emeritus|"
    r"Assistant|Associate|Full)\s+){0,3}"
    r"(?:Professor(?:\s+(?:Emeritus|of\s+Practice))?|Lecturer|Reader|(?:Research\s+)?Scientist)\b",
    re.I)
STAFF_RE = re.compile(
    r"\b(technician|technical (?:officer|staff|assistant|superintendent)|lab(?:oratory)? "
    r"(?:assistant|attendant|staff|in-?charge)|office (?:assistant|staff|superintendent)|"
    r"(?:assistant|deputy|joint) registrar|clerk|accountant|administrative (?:officer|staff|assistant)|"
    r"ph\.?\s?d\.? (?:student|scholar|candidate)|research scholar|post-?doc(?:toral)?(?: fellow| researcher)?|"
    r"junior research fellow|senior research fellow|project (?:associate|assistant|staff|engineer))\b",
    re.I)
_RESEARCH_HEADING_RE = re.compile(
    r"^\s*(?:research\s*(?:interests?|areas?|focus|topics?|expertise|profile)?|areas?\s+of\s+"
    r"(?:research|interests?|expertise|speciali[sz]ation)|speciali[sz]ations?|expertise|"
    r"interests?|current research)\s*[:\-–]?\s*$", re.I)


# --------------------------------------------------------------------------- basics
def make_soup(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html or "", "lxml")
    decode_protected_emails(soup)
    return soup


def page_title(soup: BeautifulSoup) -> str:
    return normalize_ws(soup.title.get_text(" ", strip=True)) if soup.title else ""


def is_web_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc) and \
        not SKIP_EXTENSIONS.search(parsed.path or "")


def clean_soup(soup: BeautifulSoup) -> BeautifulSoup:
    """A copy of the page without scripts, menus, footers, cookie banners and form controls."""
    copy = BeautifulSoup(str(soup), "lxml")
    for tag in copy.find_all(NOISE_TAGS):
        tag.decompose()
    for comment in copy.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    for tag in copy.select('[role="navigation"], [aria-hidden="true"], .skip-link, '
                           '#cookie-banner, .cookie-banner, .cookie-notice, #cookie-notice'):
        tag.decompose()
    return copy


def main_content(soup: BeautifulSoup) -> Tag:
    """The main content block if the page marks one clearly, otherwise <body>."""
    body = soup.body or soup
    body_len = len(body.get_text(" ", strip=True)) or 1
    best, best_len = None, 0
    for selector in ("main", '[role="main"]', "#main-content", "#maincontent", "#content",
                     "#main", ".main-content", "#primary"):
        for el in soup.select(selector):
            n = len(el.get_text(" ", strip=True))
            if n > best_len:
                best, best_len = el, n
    if best is not None and best_len >= 200 and best_len >= 0.3 * body_len:
        return best
    return body


class LinkMap:
    """Numbers each distinct URL once: add(url) -> 1, 2, 3 ..."""

    def __init__(self) -> None:
        self.by_url: dict[str, int] = {}
        self.by_id: dict[int, str] = {}

    def add(self, url: str) -> int:
        if url not in self.by_url:
            n = len(self.by_url) + 1
            self.by_url[url] = n
            self.by_id[n] = url
        return self.by_url[url]

    def get(self, link_id: int) -> str:
        return self.by_id.get(int(link_id or 0), "")


def element_text(root: Tag, base_url: str = "", links: LinkMap | None = None) -> str:
    """Readable text of an element. With `links`, every web link gets a ' [L<n>]' marker.

    Written as a loop with an explicit stack (not recursion) so very deeply nested pages
    cannot hit Python's recursion limit.
    """
    out: list[str] = []
    stack: list[tuple[str, object]] = [("node", root)]
    while stack:
        kind, node = stack.pop()
        if kind == "text":
            out.append(node)  # type: ignore[arg-type]
            continue
        if isinstance(node, Comment):
            continue
        if isinstance(node, NavigableString):
            out.append(re.sub(r"\s+", " ", str(node)))   # source line breaks are just spaces in HTML
            continue
        if not isinstance(node, Tag):
            continue
        name = (node.name or "").lower()
        if name in ("script", "style", "noscript", "template"):
            continue
        if name == "br":
            out.append("\n")
            continue
        before = after = ""
        if name in BLOCK_TAGS:
            before = after = "\n"
        elif name in CELL_TAGS:
            before = " | "
        if name == "a" and node.get("href"):
            href = str(node["href"]).strip()
            if href.lower().startswith("mailto:"):
                addr = unquote(href[7:].split("?")[0]).strip()
                label = node.get_text(" ", strip=True)
                if addr and addr.lower() not in label.lower():
                    after = f" ({addr}) "
            elif links is not None:
                absolute = urljoin(base_url, href)
                if is_web_url(absolute):
                    after = f" [L{links.add(absolute.split('#')[0])}] "
        out.append(before)
        stack.append(("text", after))
        for child in reversed(list(node.children)):
            stack.append(("node", child))
    return normalize_ws("".join(out))


# --------------------------------------------------------------------------- rule-based extraction
def find_designation(text: str) -> str:
    m = DESIGNATION_RE.search(text or "")
    return normalize_ws(m.group(0)).title() if m else ""


_JUNK_PHRASES = PROFILE_LINK_TEXT | {"email", "e-mail", "mail", "contact", "phone", "send email", "cv", "-"}


def split_phrases(text: str, max_items: int = 12) -> list[str]:
    """'EMG, gait analysis; wearable sensors' -> ['EMG', 'gait analysis', 'wearable sensors']."""
    text = re.split(r"\b(?:e-?mail|phone|tel|office|room|fax|contact)\b\s*[:\-]", text or "", flags=re.I)[0]
    pieces = re.split(r"[;,•·|\n]|\s+and\s+(?=[A-Z])|\.\s+", text)
    pieces = [p for p in pieces if 3 <= len(p.strip(" .")) <= 100 and p.strip(" .").lower() not in _JUNK_PHRASES]
    return clean_list(pieces, max_items=max_items, max_len=100)


def is_prose(text: str) -> bool:
    """A sentence or paragraph ("Our lab studies ...") rather than a list of topics."""
    text = (text or "").strip()
    return bool(re.match(r"(?:my|our|we|i|the|his|her|he|she|dr|prof)\b", text, re.I)) or \
        (text.endswith(".") and len(text.split()) >= 12)


def _text_without_link_labels(block: Tag) -> str:
    """Block text minus 'View profile' / 'Email' style link labels."""
    copy = BeautifulSoup(str(block), "lxml")
    for a in copy.find_all("a"):
        if a.get_text(" ", strip=True).lower().strip(" »›>.") in _JUNK_PHRASES:
            a.decompose()
    return normalize_ws(copy.get_text(" ", strip=True))


def _table_row_fields(row: Tag) -> dict[str, str]:
    """For a table row, map each column header (lower-case) to the cell text."""
    table = row.find_parent("table")
    if table is None:
        return {}
    header_cells = []
    thead = table.find("thead")
    if thead is not None:
        header_cells = thead.find_all(["th", "td"])
    else:
        first = table.find("tr")
        if first is not None and first is not row and first.find("th") is not None:
            header_cells = first.find_all(["th", "td"])
    cells = row.find_all(["td", "th"], recursive=False)
    if not header_cells or len(cells) != len(header_cells):
        return {}
    return {h.get_text(" ", strip=True).lower(): c.get_text(" ", strip=True) for h, c in zip(header_cells, cells)}


def _classes(tag: Tag) -> str:
    return " ".join(tag.get("class", []) or []) + " " + str(tag.get("id") or "")


def _enclosing_block(el: Tag, name_key: str, candidates: dict[int, str], max_up: int = 6) -> Tag:
    """Climb from the name element to the smallest container that holds only this person."""
    node = el
    best = el.parent if isinstance(el.parent, Tag) else el
    for _ in range(max_up):
        parent = node.parent
        if not isinstance(parent, Tag) or parent.name in ("body", "html", "[document]"):
            break
        other_people = any(id(c) in candidates and candidates[id(c)] != name_key
                           for c in parent.find_all(True))
        if other_people:
            break
        node = best = parent
        if node.name in ("li", "tr", "article", "dd") or _BLOCK_HINT.search(_classes(node)):
            break
    return best


def _profile_link_in(block: Tag, name: str, base_url: str) -> str:
    for a in block.find_all("a", href=True):
        href = str(a["href"]).strip()
        if href.lower().startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        url = urljoin(base_url, href).split("#")[0]
        if not is_web_url(url):
            continue
        text = a.get_text(" ", strip=True).lower().strip(" »›>.")
        if text in PROFILE_LINK_TEXT or clean_person_name(text).lower() == name.lower() \
                or looks_like_profile_url(url):
            return url
    return ""


def _research_from_block(text: str) -> list[str]:
    m = re.search(r"(?:research(?:\s+(?:interests?|areas?|focus))?|interests?|areas?\s+of\s+"
                  r"(?:interest|research|expertise)|speciali[sz]ation|expertise)\s*[:\-–]\s*(.+)",
                  text, re.I)
    return split_phrases(m.group(1), max_items=10) if m else []


def looks_like_profile_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return bool(re.search(r"/(faculty|people|persons?|profile|profiles|staff|directory|team|members?|"
                          r"fac|bio|biography|homepage)s?[/_-][\w.\-%~]+", path)) or "/~" in path \
        or bool(re.search(r"profile|faculty_detail|facultydetail|empid|staffid", url.lower()))


def find_person_entries(soup: BeautifulSoup, base_url: str) -> list[dict]:
    """Rule-based scan of a directory page: one dict per person found.

    Works for the common layouts: table rows, cards (<div class="card">), list items, and
    names that link to a profile page.
    """
    candidates: dict[int, str] = {}
    chosen: dict[str, Tag] = {}
    for el in soup.find_all(["a", "h2", "h3", "h4", "h5", "h6", "strong", "b", "td", "th", "li",
                             "p", "span", "div", "dt", "dd", "em", "label"]):
        if el.name != "a" and el.find(["div", "p", "li", "ul", "ol", "table", "section", "article"]):
            continue
        text = el.get_text(" ", strip=True)
        if not text or len(text) > 70 or not looks_like_person_name(text):
            continue
        if el.find_parent(["nav", "footer"]):
            continue
        key = clean_person_name(text).lower()
        candidates[id(el)] = key
        current = chosen.get(key)
        # Prefer a link (it gives us the profile URL), otherwise keep the first occurrence.
        if current is None or (el.name == "a" and current.name != "a"):
            chosen[key] = el

    entries: list[dict] = []
    for key, el in chosen.items():
        name = clean_person_name(el.get_text(" ", strip=True))
        block = _enclosing_block(el, key, candidates)
        if el.name == "a" and el.get("href"):
            profile_url = urljoin(base_url, str(el["href"]).strip()).split("#")[0]
        else:
            inner = el.find("a", href=True)
            profile_url = urljoin(base_url, str(inner["href"])).split("#")[0] if inner \
                else _profile_link_in(block, name, base_url)
            if not profile_url:  # the whole card may be wrapped in one <a href=...>
                wrapper = el.find_parent("a", href=True)
                if wrapper is not None:
                    profile_url = urljoin(base_url, str(wrapper["href"])).split("#")[0]
        if not is_web_url(profile_url) or profile_url.rstrip("/") == base_url.split("#")[0].rstrip("/"):
            profile_url = ""
        block_text = _text_without_link_labels(block)
        designation = find_designation(block_text)
        research = _research_from_block(block_text)
        if block.name == "tr":                       # tables: use the column headers
            for header, value in _table_row_fields(block).items():
                if not value:
                    continue
                if re.search(r"research|interest|area|speciali[sz]|expertise|topic", header):
                    research = research or split_phrases(value)
                elif re.search(r"designation|position|title|rank|role", header):
                    designation = designation or normalize_ws(value)
        entries.append({
            "name": name,
            "designation": designation,
            "email": best_email_for_name(extract_emails(block), name),
            "research_areas": research,
            "profile_url": profile_url,
            "is_staff": bool(STAFF_RE.search(block_text)) and not DESIGNATION_RE.search(block_text),
        })
    return entries


# Job words that can follow a name inside a card: "Reza | Ahmadi | Expert | Associate Professor".
_ROLE_WORDS = re.compile(r"\b(expert|dean|director|provost|secretary|chair|chairman|leader|manager|"
                         r"engineer|scientist|reader|rector|president|founder|coordinator)\b", re.I)
_PROFESSOR_RE = re.compile(r"\b(professor|lecturer|reader)\b", re.I)
_GROUP_HEAD_RE = re.compile(r"\b(head|leader|director)\b", re.I)


def find_professor_links(soup: BeautifulSoup, base_url: str) -> list[dict]:
    """People whose card says they are a professor and links to their own page.

    Reads cards where the whole card is one link and the name is split over several elements
    ("Timur" | "Karimov" | "Associate Professor"), which find_person_entries cannot see.
    Also used on pages that are not directories, e.g. a lab page that shows only its head.
    """
    found: dict[str, dict] = {}
    for a in soup.find_all("a", href=True):
        url = urljoin(base_url, str(a["href"]).strip()).split("#")[0]
        if url in found or not is_web_url(url) or not looks_like_profile_url(url):
            continue
        parts = [normalize_ws(s) for s in a.stripped_strings][:8]
        text = " ".join(parts)
        designation = find_designation(text)
        if len(text) > 250 or not designation:
            continue
        if not _PROFESSOR_RE.search(designation) and not _GROUP_HEAD_RE.search(text):
            continue                                  # a scientist who does not lead a group
        name = ""
        for n in range(1, min(4, len(parts)) + 1):    # longest run of leading parts that is a name
            joined = " ".join(parts[:n])
            if _ROLE_WORDS.search(joined) or DESIGNATION_RE.search(joined):
                break
            if looks_like_person_name(joined):
                name = clean_person_name(joined)
        if name:
            found[url] = {"name": name, "designation": designation, "email": "", "research_areas": [],
                          "profile_url": url}
    for e in find_person_entries(soup, base_url):
        if e["profile_url"] and e["profile_url"] not in found and not e["is_staff"] and \
                _PROFESSOR_RE.search(e["designation"]) and looks_like_profile_url(e["profile_url"]):
            found[e["profile_url"]] = e
    return list(found.values())


def find_research_text(soup: BeautifulSoup) -> str:
    """Text under a 'Research Interests' style heading on a profile page ('' if none)."""
    return " ".join(_find_research_text(soup).split())


def _find_research_text(soup: BeautifulSoup) -> str:
    for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "strong", "b", "dt", "th", "label",
                            "span", "p", "div", "li", "td"]):
        if h.name in ("p", "div", "li", "td", "span") and h.find(["p", "div", "ul", "table"]):
            continue
        label = h.get_text(" ", strip=True)
        if not label or len(label) > 300:
            continue
        # Inline form: "<p>Research Interests: EMG, gait analysis</p>"
        m = re.match(r"\s*(?:research\s*(?:interests?|areas?|focus)|areas?\s+of\s+(?:research|interest|"
                     r"expertise)|speciali[sz]ation|expertise)\s*[:\-–]\s*(.{8,})", label, re.I)
        if m:
            return m.group(1)
        if len(label) > 60 or not _RESEARCH_HEADING_RE.match(label):
            continue
        # Label inside a paragraph: "<p><strong>Research:</strong> EMG, gait</p>"
        if h.name in ("strong", "b", "span", "label") and isinstance(h.parent, Tag):
            rest = h.parent.get_text(" ", strip=True).replace(label, "", 1).strip(" :-–")
            if len(rest) >= 8:
                return rest
        # Heading followed by paragraphs or a list, until the next heading.
        texts: list[str] = []
        for nxt in h.find_all_next():
            if nxt.name in ("h1", "h2", "h3", "h4") and nxt is not h:
                break
            if nxt.name in ("li", "p", "dd", "td"):
                t = nxt.get_text(" ", strip=True)
                if t:
                    texts.append(t)
            if sum(len(t) for t in texts) > 1500:
                break
        if texts:
            return "; ".join(dict.fromkeys(texts))
    return ""


def guess_institution(title: str) -> str:
    """'Faculty | Dept of BME | Northfield University' -> 'Northfield University'."""
    parts = [p.strip() for p in re.split(r"\s[|\-–—:»]\s|\|", title or "") if p.strip()]
    for part in reversed(parts):
        if re.search(r"universit|institut|college|\biit\b|\bnit\b|\biiit\b|iisc|polytechnic|academy|"
                     r"school of", part, re.I):
            return part
    return ""


def guess_department(title: str) -> str:
    """'Faculty | Department of Biomedical Engineering | X University' -> 'Biomedical Engineering'."""
    for part in re.split(r"\s[|\-–—:»]\s|\|", title or ""):
        part = part.strip()
        m = re.search(r"(?:department|dept\.?|school|centre|center|division)\s+(?:of|for)\s+(.+)", part, re.I)
        if m:
            return m.group(1).strip()
        if re.search(r"\b(engineering|sciences?|studies|medicine|mathematics|physics|chemistry|biology|"
                     r"economics|management|humanities)\b", part, re.I) and \
                not re.search(r"universit|institut|college", part, re.I) and len(part) < 60:
            return part
    return ""
