"""Run the pipeline.

    python main.py                                   # asks for your resume and the website link
    python main.py --resume data/resume.pdf --url https://www.example.edu/faculty
    python main.py --no-llm                          # keyword mode, no API key needed

Results are saved in the output/ folder as an Excel file.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from src.config import PROJECT_ROOT, env_file_hint, get_api_key, load_config, resolve_path
from src.llm_client import LLMError, QuotaExhaustedError
from src.pipeline import PipelineError, run_pipeline
from src.resume_parser import SUPPORTED_RESUME_TYPES
from src.utils import setup_logging

BANNER = r"""
==============================================================
   AI-Powered Research Discovery & Outreach Pipeline  v2.0
==============================================================
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Find professors whose research matches your resume.")
    p.add_argument("--resume", help="Path to your resume (PDF, DOCX or TXT)")
    p.add_argument("--url", help="University, department or faculty-directory web page")
    p.add_argument("--interests", help="Interest list file (default: data/interests.txt)")
    p.add_argument("--min-score", type=int, help="Keep professors scoring at least this (0-100)")
    p.add_argument("--max-profiles", type=int, help="Read at most this many profile pages (0 = no limit)")
    p.add_argument("--max-pages", type=int, help="Page budget when searching a site for faculty pages")
    p.add_argument("--target", type=int, help="Search the whole website until this many people are seen "
                   "(0 = only the page you give)")
    p.add_argument("--model", help="Gemini model to use, e.g. gemini-3.5-flash-lite")
    p.add_argument("--no-llm", action="store_true", help="Keyword mode: no Gemini calls, no API key needed")
    p.add_argument("--fresh", action="store_true", help="Ignore cached pages and Gemini answers")
    p.add_argument("--config", help="Path to a config file (default: config.yaml)")
    p.add_argument("--verbose", "-v", action="store_true", help="Show detailed progress")
    return p.parse_args()


def default_resume(cfg: dict) -> Path | None:
    data_dir = PROJECT_ROOT / "data"
    files = sorted(f for f in data_dir.glob("*") if f.suffix.lower() in (".pdf", ".docx")) if data_dir.exists() else []
    return files[0] if len(files) == 1 else None


def ask_resume(cfg: dict) -> Path:
    default = default_resume(cfg)     
    hint = f" [Enter = data/{default.name}]" if default else ""
    while True:
        raw = input(f"Path to your resume (PDF/DOCX/TXT){hint}: ").strip().strip('"').strip("'")
        if not raw and default:
            return default
        if not raw:
            continue
        path = resolve_path(raw)
        if path.exists() and path.suffix.lower() in SUPPORTED_RESUME_TYPES:
            return path
        print("   File not found or not a PDF/DOCX/TXT file. Tip: drag the file into this window.")


def normalize_start_url(raw: str) -> str:
    raw = (raw or "").strip().strip('"').strip("'")
    if not raw:
        return ""
    if not raw.lower().startswith(("http://", "https://")):
        raw = "https://" + raw
    parsed = urlparse(raw)
    host = parsed.hostname or ""
    if "." not in host and host != "localhost":
        return ""
    return raw


def ask_url() -> str:
    while True:
        url = normalize_start_url(input("University / department / faculty page URL: "))
        if url:
            return url
        print("   Please enter a web address, e.g. https://www.example.edu/faculty")


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    if args.interests:
        cfg["paths"]["interests_file"] = args.interests
    if args.min_score is not None:
        cfg["matching"]["min_alignment_score"] = args.min_score
    if args.max_profiles is not None:
        cfg["crawler"]["max_profiles"] = args.max_profiles
    if args.max_pages is not None:
        cfg["crawler"]["max_discovery_pages"] = args.max_pages
    if args.target is not None:
        cfg["crawler"]["target_people"] = args.target
    if args.model:
        cfg["llm"]["model"] = args.model

    log_file = resolve_path(cfg["paths"]["log_dir"]) / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
    setup_logging(args.verbose, log_file)
    print(BANNER)

    use_llm = not args.no_llm
    if use_llm and not get_api_key():
        print("No Gemini API key found (GEMINI_API_KEY in the .env file). " + env_file_hint())
        if args.resume and args.url:
            return 2
        answer = input("Continue in keyword mode without the API? [y/N]: ").strip().lower()
        if answer != "y":
            return 2
        use_llm = False

    try:
        resume = resolve_path(args.resume) if args.resume else ask_resume(cfg)
        url = normalize_start_url(args.url) if args.url else ask_url()
        if not url:
            print("The --url value is not a valid web address.")
            return 2
        print("\nThis can take a while for big websites. Progress is saved, so you can stop with Ctrl+C "
              "and run again to continue.")
        result = run_pipeline(resume, url, cfg, use_llm=use_llm, fresh=args.fresh)
    except KeyboardInterrupt:
        print("\n\nStopped. Finished work is cached; run the same command again to continue.")
        return 130
    except QuotaExhaustedError as exc:
        print(f"\nGemini quota problem: {exc}\nFinished work is cached. Run again after the quota resets "
              "(midnight Pacific time), or set another llm.model in config.yaml.")
        return 1
    except (PipelineError, LLMError, FileNotFoundError, ValueError) as exc:
        print(f"\nError: {exc}")
        print(f"Details are in {log_file}")
        return 1

    kept, summary = result.kept, result.summary
    print("\n" + "=" * 62)
    print(f" Done in {summary['Run time']}.  Professors found: {summary['Professors extracted']} | "
          f"matched: {len(kept)} | filtered out: {len(result.excluded)}")
    if kept:
        print("\n Top matches:")
        for i, p in enumerate(kept[:10], start=1):
            areas = ", ".join(p.matching_areas[:3])
            print(f"  {i:>2}. {p.name}  ({p.final_score:.0f}, {p.match_level})  {areas}")
    else:
        print("\n No professor reached the minimum score. Lower matching.min_alignment_score in "
              "config.yaml or check your interests file.")
    print(f"\n Excel saved to: {result.excel_path}")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
