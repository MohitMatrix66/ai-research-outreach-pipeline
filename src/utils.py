"""Shared helpers: logging, hashing, text cleanup, person-name checks and a JSON disk cache."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

from tqdm import tqdm


# --------------------------------------------------------------------------- logging
class _TqdmHandler(logging.Handler):
    """Print log lines without breaking tqdm progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=sys.stdout)
        except Exception:  # pragma: no cover - never crash because of logging
            self.handleError(record)


def setup_logging(verbose: bool = False, log_file: Path | None = None) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console = _TqdmHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(console)

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root.addHandler(fh)

    for noisy in ("httpx", "httpx2", "httpcore", "google_genai", "google.genai",
                  "charset_normalizer", "filelock", "tldextract", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.ERROR)   # hides "Retrying (Retry(...))" noise


# --------------------------------------------------------------------------- text
def sha256(*parts: str) -> str:
    """Stable hash used as a cache key."""
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="ignore"))
        h.update(b"\x1f")
    return h.hexdigest()


def normalize_ws(text: str) -> str:
    """Collapse spaces, keep single blank lines."""
    text = (text or "").replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if " " in cut[-200:]:
        cut = cut.rsplit(" ", 1)[0]
    return cut + " ..."


def slugify(text: str, max_len: int = 50) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text or "").strip("_").lower()
    return slug[:max_len].strip("_") or "results"


def chunks(items: list, size: int) -> Iterator[list]:
    size = max(1, int(size))
    for i in range(0, len(items), size):
        yield items[i:i + size]


def clean_list(values: Iterable[str], max_items: int = 15, max_len: int = 120) -> list[str]:
    """Strip, drop empties and case-insensitive duplicates, keep order."""
    seen: set[str] = set()
    out: list[str] = []
    for value in values or []:
        v = normalize_ws(str(value)).replace("\n", " ").strip(" ;,.-•")
        if not v or len(v) > max_len:
            continue
        key = v.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
        if len(out) >= max_items:
            break
    return out


# --------------------------------------------------------------------------- person names
_TITLE_RE = re.compile(
    r"^\s*(?:(?:prof(?:essor)?|dr|mr|mrs|ms|miss|shri|smt|sri|er|asst|assoc)\.?\s+)+", re.I)
_DEGREE_RE = re.compile(
    r"\b(?:ph\.?\s?d|m\.?\s?tech|b\.?\s?tech|m\.?\s?sc|b\.?\s?sc|m\.?\s?phil|mba|frs|fna|fasc|fnae|fieee)\b\.?",
    re.I)

# Words that are never part of a person's name. Keeps "View Profile", "Medical Imaging",
# "Associate Professor" etc. from being mistaken for people.
NON_NAME_WORDS = set("""
faculty faculties department departments dept research contact about home news events event
admission admissions profile profiles view more read login logout people staff student students
alumni publication publications course courses program programme programs school schools university
institute institution centre center centres centers engineering science sciences technology lab labs
laboratory office directory page next previous prev the and of for in on at to from by with our us all
menu professor professors assistant associate adjunct emeritus visiting lecturer lecturers head hod
member members team group groups area areas interest interests project projects seminar seminars
workshop conference call apply online portal library campus life careers career jobs job tender
tenders notice notices circular gallery video videos photo photos search sitemap privacy policy terms
help faq faqs download downloads facilities facility infrastructure history vision mission overview
welcome message administration academic academics undergraduate postgraduate graduate phd btech mtech
msc scholar scholars postdoc postdoctoral fellow fellows emeriti current former past new latest
upcoming quick links link useful important click here website homepage email phone fax address map
location directions medical imaging signal signals processing systems system analysis learning machine
robotics design control materials fluid fluids thermal power energy data computing computer
computational networks network biology chemistry physics mathematics math economics management
humanities social biomedical mechanical electrical electronics civil chemical aerospace environmental
industrial bioengineering biotechnology neuroscience informatics statistics applied intelligence
artificial language languages studies manufacturing structures structural dynamics mechanics
biomechanics nanotechnology quantum optics photonics communication communications wireless embedded
software hardware security theory algorithms modeling modelling simulation clinical health healthcare
medicine rehabilitation sports human motion gait emg eeg ecg heat transfer smart grid grids deep neural
robot wearable sensors sensor devices device instrumentation image images audio speech text natural
advanced introduction fundamentals principles basic topics special selected modern national
international annual journal journals proceedings book books chapter patents patent awards award
honors honours teaching service biography bio cv resume curriculum vitae education experience
employment positions position funding grants sponsored consultancy collaborators collaboration
openings opening vacancies prospective join india
""".split())

_NAME_PARTICLES = {"de", "da", "del", "der", "van", "von", "bin", "binti", "al", "el", "la", "le",
                   "di", "du", "dos", "das", "y", "e"}
_NAME_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-.]+")


def _name_tokens_ok(tokens: list[str]) -> bool:
    for tok in tokens:
        low = tok.lower().strip(".,")
        if low in NON_NAME_WORDS:
            return False
        if low in _NAME_PARTICLES:
            continue
        if not tok[0].isupper() or not _NAME_TOKEN_RE.fullmatch(tok):
            return False
    return any(len(t.strip(".")) >= 2 for t in tokens)


def clean_person_name(raw: str) -> str:
    """'Dr. Ananya Rao, Ph.D. (HOD)' -> 'Ananya Rao'; 'Rao, Ananya' -> 'Ananya Rao'."""
    name = normalize_ws(raw or "").replace("\n", " ")
    name = re.sub(r"\(.*?\)|\[.*?\]", " ", name)
    name = _TITLE_RE.sub("", name).strip()
    if "," in name:
        first, rest = name.split(",", 1)
        rest_clean = _DEGREE_RE.sub("", rest).strip(" .,")
        rest_tokens = rest_clean.split()
        if rest_tokens and len(first.split()) == 1 and len(rest_tokens) <= 3 and _name_tokens_ok(rest_tokens):
            name = f"{rest_clean} {first}"          # "Rao, Ananya" -> "Ananya Rao"
        else:
            name = first                           # "Ananya Rao, PhD" -> "Ananya Rao"
    name = re.split(r"\s+[|–—-]\s+", name)[0]
    name = _DEGREE_RE.sub("", name)
    name = _TITLE_RE.sub("", name.strip())
    name = re.sub(r"\s+", " ", name).strip(" .,:;-")
    if name.isupper():
        name = name.title()
    return name


def looks_like_person_name(text: str) -> bool:
    """Heuristic check: does this short text look like a person's name?"""
    if not text:
        return False
    text = normalize_ws(text).replace("\n", " ")
    if not 4 <= len(text) <= 70:
        return False
    if any(ch.isdigit() for ch in text) or "@" in text or "/" in text or ":" in text:
        return False
    name = clean_person_name(text)
    tokens = name.split()
    if not 2 <= len(tokens) <= 5:
        return False
    return _name_tokens_ok(tokens)


def name_appears_in(name: str, text: str) -> bool:
    """True if every name token (3+ letters) occurs in text. Guards against invented names."""
    low = (text or "").lower()
    tokens = [t.strip(".").lower() for t in name.split() if len(t.strip(".")) >= 3]
    return bool(tokens) and all(t in low for t in tokens)


# --------------------------------------------------------------------------- cache
class JsonCache:
    """Tiny key -> JSON file cache. Re-running the pipeline reuses finished work.

    read=False (the --fresh flag) ignores what is stored but still writes new results.
    """

    def __init__(self, folder: Path, read: bool = True):
        self.folder = Path(folder)
        self.read = read
        self.folder.mkdir(parents=True, exist_ok=True)
        self.hits = 0

    def _path(self, key: str) -> Path:
        return self.folder / key[:2] / f"{key}.json"

    def get(self, key: str) -> Any | None:
        if not self.read:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
