"""Load settings from config.yaml and the API key from .env."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Folder that contains main.py (one level above src/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Used when a key is missing from config.yaml, so an incomplete config still works.
DEFAULTS: dict[str, Any] = {
    "paths": {
        "interests_file": "data/interests.txt",
        "output_dir": "output",
        "cache_dir": "cache",
        "log_dir": "logs",
    },
    "llm": {
        "api": "interactions",              # "interactions" (recommended) or "generate_content"
        "model": "gemini-3.5-flash-lite",
        "fallback_model": "gemini-3.1-flash-lite",
        "embedding_model": "gemini-embedding-001",
        "embedding_dimensions": 768,
        "temperature": None,                # None = model default (recommended for Gemini 3)
        "thinking_level": "low",
        "requests_per_minute": 10,
        "max_retries": 6,
        "timeout_seconds": 180,
    },
    "crawler": {
        "max_discovery_pages": 80,
        "max_depth": 3,
        "target_people": 0,                 # 0 = stop at the given directory page
        "give_up_after": 60,                # stop that search after this many pages without a new person
        "max_listing_pages": 30,
        "max_profiles": 0,                  # 0 = no limit
        "fetch_profile_pages": True,
        "follow_external_profiles": True,
        "request_delay_seconds": 1.0,
        "timeout_seconds": 20,
        "respect_robots_txt": True,
        "verify_ssl": True,
        "render_javascript": False,
        "browser_executable_path": "",
        "page_cache_days": 7,
        "user_agent": (
            "Mozilla/5.0 (compatible; ResearchOutreachPipeline/2.0; "
            "academic research-internship search)"
        ),
    },
    "extraction": {
        "listing_max_chars": 30000,
        "profile_max_chars": 6000,
        "profile_batch_size": 4,
    },
    "publications": {
        "enabled": True,                    # look up papers in OpenAlex when a page has no research text
    },
    "matching": {
        "min_alignment_score": 50,
        "llm_weight": 1.0,
        "semantic_weight": 0.0,
        "judge_batch_size": 10,
        "max_llm_candidates": 300,
    },
    "output": {
        "include_excluded_sheet": False,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    """Return base updated with override, merging nested dictionaries."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read config.yaml (if present) on top of DEFAULTS, and load .env into os.environ."""
    load_dotenv(PROJECT_ROOT / ".env")
    config_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    user_cfg: dict[str, Any] = {}
    if config_path.exists():
        with open(config_path, encoding="utf-8") as fh:
            user_cfg = yaml.safe_load(fh) or {}
    return deep_merge(DEFAULTS, user_cfg)


def get_api_key() -> str | None:
    """The Gemini API key from the environment (.env is loaded by load_config)."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key and key.strip() and "your" not in key.lower():
        return key.strip()
    return None


def resolve_path(path: str | Path) -> Path:
    """Relative paths are taken relative to the project folder, not the terminal folder."""
    p = Path(str(path).strip().strip('"').strip("'")).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def env_file_hint() -> str:
    """Explain the most common reasons the key is not found."""
    if (PROJECT_ROOT / ".env.txt").exists():
        return ("Found '.env.txt': rename it to '.env' (Windows hides the .txt part; turn on "
                "View > File name extensions in Explorer).")
    if not (PROJECT_ROOT / ".env").exists():
        return "There is no .env file yet: copy .env.example to .env and paste your key into it."
    return "The .env file exists but GEMINI_API_KEY in it is empty or still the placeholder."
