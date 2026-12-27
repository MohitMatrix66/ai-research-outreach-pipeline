"""End-to-end pipeline: resume -> research profile -> crawl -> extract -> score -> Excel."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from .config import get_api_key, resolve_path
from .crawler import Crawler, normalize_url, registered_domain
from .exporter import write_excel
from .extractor import (build_professors, dedupe_entries, entries_from_professor_links, extract_directory,
                        extract_profiles, listing_texts, prepare_profile_pages)
from .fetcher import Fetcher
from .html_tools import guess_institution
from .llm_client import LLMClient
from .matcher import rank_professors
from .profile_builder import build_research_profile
from .publications import add_publication_info
from .resume_parser import read_interests, read_resume, redact_contact_info
from .schemas import Professor
from .utils import JsonCache, slugify

log = logging.getLogger(__name__)


STEP_NAMES = {"ResearchProfile": "your profile", "ListingExtraction": "directory pages",
              "ProfileBatch": "professor pages", "JudgeBatch": "scoring"}


class PipelineError(RuntimeError):
    """A problem the user can fix (message is shown as-is)."""


@dataclass
class RunResult:
    excel_path: Path
    kept: list[Professor]
    excluded: list[Professor]
    summary: dict


def _duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def run_pipeline(resume_path: Path, start_url: str, cfg: dict, use_llm: bool = True,
                 fresh: bool = False, llm=None) -> RunResult:
    started = time.time()
    cache_root = resolve_path(cfg["paths"]["cache_dir"])
    output_dir = resolve_path(cfg["paths"]["output_dir"])
    crawler_cfg, extraction_cfg = cfg["crawler"], cfg["extraction"]

    # ---------------------------------------------------------------- 1. resume
    log.info("\n[1/6] Reading your resume and interests")
    resume_text = read_resume(resume_path)
    interests_file = resolve_path(cfg["paths"]["interests_file"])
    interests = read_interests(interests_file)
    log.info("      %s: %d words | %d interests in %s", resume_path.name, len(resume_text.split()),
             len(interests), interests_file.name)
    if not interests:
        log.warning("   ! %s is empty. Matching will rely on the resume alone.", interests_file)

    if llm is None and use_llm:
        api_key = get_api_key()
        if not api_key:
            raise PipelineError("No Gemini API key found. Put GEMINI_API_KEY=... in the .env file "
                                "(see README), or run with --no-llm for keyword mode.")
        llm = LLMClient(api_key, cfg["llm"], JsonCache(cache_root / "llm", read=not fresh))
    mode = f"Gemini: {llm.model}" if llm is not None else "keyword mode, no API"

    # ---------------------------------------------------------------- 2. research profile
    log.info("\n[2/6] Building your research profile  (%s)", mode)
    profile = build_research_profile(redact_contact_info(resume_text), interests, llm)
    log.info("      Core areas: %s", "; ".join(profile.core_research_areas[:6]))
    if profile.relevant_departments:
        log.info("      Likely departments: %s", "; ".join(profile.relevant_departments[:6]))

    # ---------------------------------------------------------------- 3. crawl
    log.info("\n[3/6] Looking for faculty pages on %s", start_url)
    fetcher = Fetcher(crawler_cfg, JsonCache(cache_root / "pages", read=not fresh))
    try:
        crawler = Crawler(fetcher, crawler_cfg)
        try:
            listings, report = crawler.discover(start_url, profile.relevant_departments + profile.core_research_areas[:6])
        except RuntimeError as exc:
            raise PipelineError(str(exc)) from exc
        if not listings and not report.professor_links:
            raise PipelineError(
                "No faculty directory was found. Try giving the department's 'Faculty' or 'People' page "
                "directly, raise crawler.max_discovery_pages in config.yaml, or (if the page needs "
                "JavaScript) set crawler.render_javascript: true.")
        how = "the link you gave is a faculty directory" if report.start_was_listing and \
            not crawler.target_people else f"searched {report.pages_visited} pages"
        log.info("      Directory pages found: %d (%s)", len(listings), how)
        for lp in listings[:8]:
            log.info("        - %s", lp.page.final_url)
        if len(listings) > 8:
            log.info("        - ... and %d more", len(listings) - 8)

        # ------------------------------------------------------------ 4. extract
        log.info("\n[4/6] Extracting professor details")
        # Cards first: their links are read from the page itself, so they win over Gemini's answers.
        entries = entries_from_professor_links(list(report.professor_links.values()))
        texts = listing_texts(listings) if llm is not None else [None] * len(listings)
        for lp, text in tqdm(list(zip(listings, texts)), desc="   Reading directory pages", unit="page",
                             leave=False, disable=None):
            entries.extend(extract_directory(lp, llm, int(extraction_cfg["listing_max_chars"]), text))
        entries = dedupe_entries(entries)
        log.info("      People listed: %d", len(entries))

        site = registered_domain(start_url)
        urls, seen = [], set()
        for e in entries:
            if not e.profile_url or normalize_url(e.profile_url) in seen:
                continue
            if registered_domain(e.profile_url) != site and not crawler_cfg.get("follow_external_profiles", True):
                continue
            seen.add(normalize_url(e.profile_url))
            urls.append(e.profile_url)
        max_profiles = int(crawler_cfg.get("max_profiles", 0) or 0)
        if max_profiles and len(urls) > max_profiles:
            log.info("      Reading the first %d of %d profile pages (crawler.max_profiles)", max_profiles, len(urls))
            urls = urls[:max_profiles]

        pages = []
        if crawler_cfg.get("fetch_profile_pages", True):
            for url in tqdm(urls, desc="   Fetching profile pages", unit="page", leave=False, disable=None):
                page = fetcher.fetch(url)
                if page is not None:
                    pages.append(page)
        profile_pages = prepare_profile_pages(pages, int(extraction_cfg["profile_max_chars"]))
        profiles = extract_profiles(profile_pages, llm, int(extraction_cfg["profile_batch_size"]))

        institution = next((guess_institution(lp.title) for lp in listings if guess_institution(lp.title)), "") \
            or registered_domain(start_url)
        professors = build_professors(entries, profiles, institution)
        from_website = sum(1 for p in professors if p.has_research_info())
        from_papers = 0
        if cfg.get("publications", {}).get("enabled", True):
            from_papers = add_publication_info(professors, site, institution, JsonCache(
                cache_root / "openalex", read=not fresh))
        with_research = sum(1 for p in professors if p.has_research_info())
        with_email = sum(1 for p in professors if p.email)
        log.info("      Profile pages read: %d | Professors: %d (research info: %d, email: %d)",
                 len(profile_pages), len(professors), with_research, with_email)
        if from_papers:
            log.info("      Research info added from published papers (OpenAlex): %d", from_papers)
    finally:
        fetcher.close()

    if not professors:
        raise PipelineError("Faculty pages were found, but no professors could be extracted from them. "
                            "Run with --verbose and see logs/ for details.")

    # ---------------------------------------------------------------- 5. score
    log.info("\n[5/6] Scoring research alignment")
    kept, excluded, info = rank_professors(profile, professors, llm, cfg["matching"])
    threshold = cfg["matching"]["min_alignment_score"]

    # ---------------------------------------------------------------- 6. export
    log.info("\n[6/6] Writing the Excel sheet")
    now = datetime.now()
    stats = getattr(llm, "stats", {}) if llm is not None else {}
    summary = {
        "Run date": now.strftime("%Y-%m-%d %H:%M"),
        "Start URL": start_url,
        "University": institution,
        "Mode": mode,
        "Directory pages found": len(listings),
        "Pages visited while searching": report.pages_visited,
        "People listed in directories": len(entries),
        "Profile pages read": len(profile_pages),
        "Professors extracted": len(professors),
        "Research info on the university website": from_website,
        "Research info added from papers (OpenAlex)": from_papers,
        "Professors with research info": with_research,
        "No research info (sheet Check By Hand)": len(professors) - with_research,
        "Professors with email": with_email,
        "Professors scored": info.get("judged", len(professors)),
        f"Matched (score >= {threshold})": len(kept),
        "Filtered out": len(excluded),
        "Similarity method": info.get("similarity_method", ""),
        "Gemini calls (cache hits)": f"{stats.get('calls', 0)} ({stats.get('cache_hits', 0)})" if stats else "-",
        "Tokens used": stats.get("tokens", 0) if stats else "-",
        "Tokens by step": "; ".join(f"{STEP_NAMES.get(k, k)}: {v}" for k, v in
                                    (stats.get("tokens_by_step") or {}).items()) or "-",
        "Run time": _duration(time.time() - started),
    }
    filename = f"{slugify(institution)}_{now.strftime('%Y%m%d_%H%M%S')}.xlsx"
    excel_path = write_excel(output_dir / filename, kept, excluded, summary, profile,
                             include_excluded=bool(cfg["output"].get("include_excluded_sheet", False)))

    runs_dir = cache_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / filename.replace(".xlsx", ".json")).write_text(json.dumps(
        {"summary": summary, "profile": profile.model_dump(),
         "professors": [asdict(p) for p in kept + excluded]}, indent=2, ensure_ascii=False), encoding="utf-8")
    return RunResult(excel_path=excel_path, kept=kept, excluded=excluded, summary=summary)
