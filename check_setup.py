"""Check that everything is ready before your first real run.

    python check_setup.py
"""

from __future__ import annotations

import importlib
import platform
import sys
import tempfile
from pathlib import Path

PACKAGES = [("google.genai", "google-genai"), ("requests", "requests"), ("bs4", "beautifulsoup4"),
            ("lxml", "lxml"), ("pandas", "pandas"), ("openpyxl", "openpyxl"), ("pypdf", "pypdf"),
            ("docx", "python-docx"), ("dotenv", "python-dotenv"), ("yaml", "PyYAML"), ("tqdm", "tqdm"),
            ("tldextract", "tldextract"), ("pydantic", "pydantic")]


def main() -> int:
    ok = True
    print(f"1) Python {platform.python_version()}")
    if sys.version_info < (3, 10):
        print("   ! Python 3.10 or newer is needed.")
        return 1

    print("2) Packages")
    missing = []
    for module, pip_name in PACKAGES:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print("   ! Missing: " + ", ".join(missing) + "\n     Run: pip install -r requirements.txt")
        return 1
    print("   all installed")

    from pydantic import BaseModel

    from src.config import PROJECT_ROOT, env_file_hint, get_api_key, load_config, resolve_path
    from src.llm_client import LLMClient
    from src.resume_parser import read_interests
    from src.utils import JsonCache

    cfg = load_config()
    print("3) Your files")
    interests = read_interests(resolve_path(cfg["paths"]["interests_file"]))
    print(f"   interests: {len(interests)} lines in {cfg['paths']['interests_file']}")
    resumes = [p.name for p in (PROJECT_ROOT / "data").glob("*")
               if p.suffix.lower() in (".pdf", ".docx", ".txt") and p.name != "interests.txt"]
    print("   resume files in data/: " + (", ".join(resumes) if resumes else "none (you can also type a path when asked)"))

    print("4) Gemini API key")
    key = get_api_key()
    if not key:
        print("   ! Not found. " + env_file_hint() + "\n"
              "     Create a key at https://aistudio.google.com/apikey and paste it after GEMINI_API_KEY=\n"
              "     (or run main.py --no-llm for keyword mode).")
        return 1
    print(f"   found (ends with ...{key[-4:]})")

    print("5) Models your key can use")
    from google import genai
    text_models, embed_models = set(), set()
    try:
        client = genai.Client(api_key=key)      # keep it in a variable: a temporary client closes too early
        for m in client.models.list():
            name = (m.name or "").replace("models/", "")
            actions = set(getattr(m, "supported_actions", None) or [])
            if "generateContent" in actions:
                text_models.add(name)
            if "embedContent" in actions:
                embed_models.add(name)
        flash = sorted(n for n in text_models if "flash" in n)
        print("   text (flash): " + ", ".join(flash[:25]))
        print("   embeddings:   " + ", ".join(sorted(embed_models)[:10]))
        for label, wanted, pool in [("llm.model", cfg["llm"]["model"], text_models),
                                    ("llm.fallback_model", cfg["llm"]["fallback_model"], text_models),
                                    ("llm.embedding_model", cfg["llm"]["embedding_model"], embed_models)]:
            status = "available" if wanted in pool else "NOT in the list - pick one from above in config.yaml"
            print(f"   {label} = {wanted}: {status}")
    except Exception as exc:
        print(f"   ! Could not list models: {exc}")
        ok = False

    print("6) Test calls")

    class Ping(BaseModel):
        reply: str
        number: int

    llm = LLMClient(key, cfg["llm"], JsonCache(Path(tempfile.mkdtemp())))
    try:
        answer = llm.generate_json('Return reply="pong" and number=7.', Ping)
        print(f"   generation OK: {llm.model} via the {llm.api} API -> {answer.reply}, {answer.number}")
    except Exception as exc:
        print(f"   ! Generation failed: {exc}")
        ok = False
    try:
        vectors = llm.embed(["gait analysis", "surface EMG signal processing"])
        print(f"   embeddings OK: {len(vectors[0])} numbers per text")
    except Exception as exc:
        print(f"   ! Embeddings failed ({exc}). The pipeline will fall back to TF-IDF similarity.")

    print("\nAll good. Run:  python main.py" if ok else "\nFix the items marked with ! and run this again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
