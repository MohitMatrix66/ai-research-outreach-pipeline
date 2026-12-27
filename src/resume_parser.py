"""Read the resume (PDF, DOCX or TXT) and the interest list."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .utils import normalize_ws

log = logging.getLogger(__name__)

SUPPORTED_RESUME_TYPES = {".pdf", ".docx", ".txt", ".md"}


def read_resume(path: Path) -> str:
    """Return the resume's plain text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Resume not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif suffix == ".docx":
        import docx
        document = docx.Document(str(path))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(parts)
    elif suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported resume type '{suffix}'. Use PDF, DOCX or TXT.")
    text = normalize_ws(text)
    if len(text) < 200:
        log.warning("   ! Only %d characters could be read from the resume. If it is a scanned PDF, "
                    "export it again as a text PDF or save it as .docx/.txt.", len(text))
    return text


def read_interests(path: Path) -> list[str]:
    """One interest per line. Blank lines and lines starting with # are ignored."""
    path = Path(path)
    if not path.exists():
        return []
    interests = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("#"):
            continue
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip(" -*•\t")
        if line:
            interests.append(line)
    return interests


def redact_contact_info(text: str) -> str:
    """Remove emails, phone numbers and profile links before the resume is sent to the API.
    They are not needed for matching, so they do not need to leave your computer."""
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[email]", text)
    text = re.sub(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com)/\S+", "[link]", text, flags=re.I)

    def phone(match: re.Match) -> str:
        return "[phone]" if len(re.sub(r"\D", "", match.group(0))) >= 10 else match.group(0)

    return re.sub(r"\+?\(?\d[\d\s().-]{8,}\d", phone, text)
