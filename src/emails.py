"""Find email addresses on a page, including the hidden / obfuscated ones.

Handles:  name@uni.edu  |  mailto: links  |  name [at] uni [dot] edu  |  name(at)uni(dot)ac(dot)in
          name at uni dot edu  |  Cloudflare "email protection" (data-cfemail)
"""

from __future__ import annotations

import re
from urllib.parse import unquote

from bs4 import BeautifulSoup, Tag

EMAIL_RE = re.compile(
    r"(?<![\w.+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24})(?![\w-])")
_EMAIL_FULL_RE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,24}")

# A "dot" written as [dot] / (dot) / {dot} / " dot ", or a plain "." with no spaces around it.
_DOT = r"(?:\s*[\[\(\{<]\s*dot\s*[\]\)\}>]\s*|\s+dot\s+|\.)"
_DOMAIN = r"([A-Za-z0-9-]+(?:" + _DOT + r"[A-Za-z0-9-]+)+)"
_USER = r"([A-Za-z0-9._%+-]+)"
# name [at] uni [dot] edu   /   name(at)uni.edu   /   name[@]uni.edu
_BRACKET_RE = re.compile(_USER + r"\s*[\[\(\{<]\s*(?:at|@)\s*[\]\)\}>]\s*" + _DOMAIN, re.I)
# name at uni dot edu   (must contain at least one written "dot", checked below)
_WORD_RE = re.compile(r"\b" + _USER + r"\s+at\s+" + _DOMAIN, re.I)
# name@uni [dot] edu
_ATSIGN_RE = re.compile(_USER + r"\s*@\s*" + _DOMAIN, re.I)

_FILE_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "bmp", "ico", "css", "js", "pdf",
              "doc", "docx", "zip", "mp4", "mp3", "html", "htm", "php", "aspx"}

# Shared / role mailboxes that are not a professor's personal address.
_GENERIC_LOCAL = {
    "webmaster", "info", "admin", "administrator", "office", "contact", "admissions", "admission",
    "registrar", "noreply", "no-reply", "donotreply", "support", "enquiry", "enquiries", "inquiry",
    "helpdesk", "web", "hr", "jobs", "careers", "dean", "director", "hod", "head", "secretary",
    "reception", "library", "accounts", "media", "press", "news", "events", "alumni", "placement",
    "placements", "tnp", "academic", "academics", "feedback", "postmaster", "root", "sales",
    "marketing", "chair", "dept", "department", "general", "mail", "email", "example", "name",
    "yourname", "user", "username", "privacy", "security", "it", "itsupport",
}
_GENERIC_PARTS = {"office", "admin", "info", "hod", "head", "webmaster", "admissions", "secretary",
                  "dean", "director", "noreply", "helpdesk", "support", "contact"}


def decode_cfemail(hex_string: str) -> str:
    """Decode Cloudflare's email protection: first byte is an XOR key for the rest."""
    try:
        key = int(hex_string[:2], 16)
        return "".join(chr(int(hex_string[i:i + 2], 16) ^ key) for i in range(2, len(hex_string), 2))
    except (ValueError, IndexError):
        return ""


def decode_protected_emails(soup: BeautifulSoup) -> None:
    """Replace Cloudflare-protected emails in the soup with readable addresses (in place)."""
    for el in soup.select("[data-cfemail]"):
        addr = decode_cfemail(el.get("data-cfemail", ""))
        if addr:
            el.replace_with(addr)
    for a in soup.select('a[href*="/cdn-cgi/l/email-protection"]'):
        href = a.get("href", "")
        addr = decode_cfemail(href.split("#", 1)[1]) if "#" in href else ""
        if addr:
            a["href"] = "mailto:" + addr
            if not EMAIL_RE.search(a.get_text(" ", strip=True)):
                a.string = addr


def normalize_email(raw: str) -> str:
    """Lowercase and validate. Returns '' for anything that is not a usable address."""
    email = unquote((raw or "").strip()).strip(" .,;:<>()[]{}\"'").lower()
    if email.startswith("mailto:"):
        email = email[7:]
    email = email.split("?")[0]
    if not _EMAIL_FULL_RE.fullmatch(email):
        return ""
    if email.rsplit(".", 1)[-1] in _FILE_TLDS:
        return ""
    return email


def _from_obfuscated(user: str, domain: str) -> str:
    domain = re.sub(r"\s*[\[\(\{<]\s*dot\s*[\]\)\}>]\s*|\s+dot\s+", ".", domain, flags=re.I)
    return normalize_email(f"{user}@{domain.replace(' ', '')}")


def emails_in_text(text: str) -> list[str]:
    found: list[str] = []

    def add(email: str) -> None:
        if email and email not in found:
            found.append(email)

    for m in EMAIL_RE.finditer(text):
        add(normalize_email(m.group(1)))
    for m in _BRACKET_RE.finditer(text):
        add(_from_obfuscated(m.group(1), m.group(2)))
    for m in _ATSIGN_RE.finditer(text):
        if re.search(r"[\[\(\{<]\s*dot|\s+dot\s+", m.group(2), re.I):
            add(_from_obfuscated(m.group(1), m.group(2)))
    for m in _WORD_RE.finditer(text):
        if re.search(r"\s+dot\s+|[\[\(\{<]\s*dot", m.group(2), re.I):   # avoids "PhD at MIT. He ..."
            add(_from_obfuscated(m.group(1), m.group(2)))
    return found


def extract_emails(soup: BeautifulSoup | Tag) -> list[str]:
    """All email addresses in a soup or element, in page order, lowercase, no duplicates."""
    found: list[str] = []

    def add(email: str) -> None:
        email = normalize_email(email)
        if email and email not in found:
            found.append(email)

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.lower().startswith("mailto:"):
            for part in re.split(r"[,;]", unquote(href[7:].split("?")[0])):
                add(part)
        elif "/cdn-cgi/l/email-protection#" in href:
            add(decode_cfemail(href.split("#", 1)[1]))
    for el in soup.select("[data-cfemail]"):
        add(decode_cfemail(el.get("data-cfemail", "")))
    for email in emails_in_text(soup.get_text(" ")):
        add(email)
    return found


def is_generic_email(email: str) -> bool:
    local = email.split("@")[0].lower()
    if local in _GENERIC_LOCAL:
        return True
    parts = re.split(r"[._\-+]", local)
    return any(p in _GENERIC_PARTS for p in parts if p)


def best_email_for_name(emails: list[str], name: str, allow_single: bool = True) -> str:
    """Pick the address that most likely belongs to `name`.

    If no address resembles the name, return the only personal address when allow_single
    is True (sensible on a person's own profile page), otherwise ''.
    """
    personal = [e for e in emails if not is_generic_email(e)]
    if not personal:
        return ""
    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{2,}", name or "")]

    def score(email: str) -> int:
        local = email.split("@")[0].lower()
        s = sum(len(t) for t in tokens if len(t) >= 3 and t in local)
        if len(tokens) >= 2:
            first, last = tokens[0], tokens[-1]
            if local.startswith(first[0] + last) or local.startswith(last + first[0]) or \
                    local.startswith(first + last[0]):
                s += 3
        return s

    best = max(personal, key=score)
    if score(best) > 0:
        return best
    return personal[0] if (allow_single and len(personal) == 1) else ""
