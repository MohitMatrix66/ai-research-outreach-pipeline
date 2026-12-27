"""Score how well each professor's research matches the student, then rank and filter.

Two-stage ranking (the same idea as search engines: fast recall, then careful re-ranking):
  1. Semantic similarity: Gemini embeddings of the student profile vs. each professor's research
     text, compared with cosine similarity. Cheap, and runs on every professor.
  2. LLM judgment: Gemini reads the top candidates in batches and scores them 0-100 with a rubric,
     naming the shared topics, a reason, and a talking point for your email.
By default the Match Score is the judgment itself (llm_weight 1.0, semantic_weight 0.0) and
similarity breaks ties; set semantic_weight > 0 in config.yaml to blend similarity into the score.
Professors whose Match Score is below min_alignment_score are removed.

Without an API key everything still works with keyword overlap + TF-IDF similarity (less accurate).
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter

from tqdm import tqdm

from .llm_client import LLMError, QuotaExhaustedError
from .prompts import JUDGE_PROFESSOR_BLOCK, JUDGE_PROMPT, JUDGE_SYSTEM, PROMPT_VERSION
from .schemas import JudgeBatch, Professor, ResearchProfile, level_for_score
from .utils import chunks, clean_list, sha256, truncate

log = logging.getLogger(__name__)

STOPWORDS = set("""
a an the and or of for in on at to from by with without into onto over under about as is are was
were be been being this that these those it its their his her our your my we you they he she i me
him them us do does did done have has had having not no nor but if then than so such very can could
should would may might will shall must also more most less least other others some any each every
all both either neither one two three via per using use used based new etc including include includes
work works working research interests interest areas area topics topic focus field fields current
currently group lab laboratory professor dr prof department university institute school studies
study student students project projects experience skills skill year years
""".split())


# --------------------------------------------------------------------------- text similarity helpers
def _stem(word: str) -> str:
    """Very small stemmer so 'signals'/'signal' and 'biomechanical'/'biomechanics' match."""
    for suffix, repl in (("ical", "ic"), ("ics", "ic"), ("ies", "y"), ("ing", ""), ("ed", ""),
                         ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9]+", (text or "").lower())
    return [_stem(w) for w in words if w not in STOPWORDS and len(w) > 2]


def tfidf_similarities(query: str, documents: list[str]) -> list[float]:
    """Cosine similarity between the query and each document using TF-IDF weights."""
    query_tokens = tokenize(query)
    doc_tokens = [tokenize(d) for d in documents]
    n_docs = len(documents) + 1
    df: Counter = Counter()
    for toks in doc_tokens + [query_tokens]:
        df.update(set(toks))
    idf = {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def vector(tokens: list[str]) -> dict[str, float]:
        return {t: (1 + math.log(c)) * idf[t] for t, c in Counter(tokens).items()}

    q = vector(query_tokens)
    q_norm = math.sqrt(sum(v * v for v in q.values()))
    sims = []
    for toks in doc_tokens:
        d = vector(toks)
        d_norm = math.sqrt(sum(v * v for v in d.values()))
        dot = sum(w * d.get(t, 0.0) for t, w in q.items())
        sims.append(dot / (q_norm * d_norm) if q_norm and d_norm else 0.0)
    return sims


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# Too common to count as a research keyword on their own (they still count inside phrases).
GENERIC_WORDS = set("""
analysis processing system systems engineering science sciences technology technologies design data
model models modeling modelling method methods application applications human surface development
control learning study novel advanced tech btech mtech dual degree email phone mobile address
linkedin github cgpa gpa india institute college education skills internship intern present python
matlab numpy scipy pandas matplotlib excel tools tool software programming language languages
english hindi team teams member lead built using developed implemented
""".split())


def plain_words(text: str) -> list[str]:
    """Distinctive lower-case words (no stemming, no stop-words, no generic words)."""
    text = re.sub(r"\[[a-z]+\]", " ", (text or "").lower())      # "[email]" placeholders
    words = re.findall(r"[a-z][a-z0-9\-]+", text)
    return [w for w in words if w not in STOPWORDS and w not in GENERIC_WORDS and len(w) > 2]


def keyword_judgment(profile: ResearchProfile, text: str) -> tuple[int, list[str]]:
    """Offline score from phrase overlap between the student's profile and the professor's text.

    Each phrase earns weight * coverage^2 (coverage = share of its words found), so a full match
    counts fully and a half match only a quarter. Core areas weigh most, single keywords least.
    """
    text_tokens = set(tokenize(text))
    weighted = ([(p, 3.0) for p in profile.core_research_areas] +
                [(p, 2.0) for p in profile.methods_and_techniques] +
                [(p, 2.0) for p in profile.application_domains] +
                [(p, 1.0) for p in profile.keywords] +
                [(p, 0.5) for p in profile.related_fields])
    total, matched, seen = 0.0, [], set()
    for phrase, weight in weighted:
        toks = tokenize(phrase)
        key = " ".join(toks)
        if not toks or key in seen:
            continue
        seen.add(key)
        coverage = sum(1 for t in toks if t in text_tokens) / len(toks)
        if coverage >= 0.5:
            total += weight * coverage ** 2
        if coverage >= (1.0 if len(toks) <= 3 else 0.75):
            matched.append(phrase)
    return round(100 * (1 - math.exp(-total / 6.0))), matched[:5]


# --------------------------------------------------------------------------- stage 1: similarity
def add_semantic_similarity(profile: ResearchProfile, professors: list[Professor], llm) -> str:
    """Fill professor.semantic_similarity. Returns the method used."""
    texts = [p.research_text() or f"{p.designation} {p.department}" for p in professors]
    if llm is not None:
        try:
            vectors = llm.embed([profile.as_text()] + texts)
            student = vectors[0]
            for prof, vec in zip(professors, vectors[1:]):
                prof.semantic_similarity = round(cosine(student, vec), 4)
            return "gemini-embeddings"
        except Exception as exc:  # embeddings are a bonus: never fail the run because of them
            log.warning("   ! Embeddings failed (%s). Using TF-IDF similarity instead.", exc)
    for prof, sim in zip(professors, tfidf_similarities(profile.as_text(), texts)):
        prof.semantic_similarity = round(sim, 4)
    return "tf-idf"


# --------------------------------------------------------------------------- stage 2: judgment
def _apply_keyword_score(profile: ResearchProfile, prof: Professor, label: str = "keyword") -> None:
    score, matched = keyword_judgment(profile, prof.research_text())
    if not prof.has_research_info():
        score = min(score, 20)
    prof.llm_score = score
    prof.match_level = level_for_score(score)
    prof.matching_areas = matched
    prof.reason = ("Shares: " + ", ".join(matched)) if matched else "No shared keywords found."
    prof.talking_point = ""
    prof.scored_by = label


def _professor_block(pid: int, prof: Professor) -> str:
    research = prof.research_text() or "Research information: (not found on the website)"
    return JUDGE_PROFESSOR_BLOCK.format(pid=pid, name=prof.name, designation=prof.designation or "-",
                                        department=prof.department or "-", research=truncate(research, 1500))


def judge_professors(profile: ResearchProfile, professors: list[Professor], llm, batch_size: int = 10) -> None:
    """Fill llm_score, match_level, matching_areas, reason, talking_point for each professor."""
    if llm is None:
        for prof in professors:
            _apply_keyword_score(profile, prof)
        return

    profile_block = profile.for_prompt()
    pending: list[tuple[Professor, str]] = []
    for prof in professors:
        key = sha256(PROMPT_VERSION, "judge", profile_block, prof.name, prof.research_text())
        cached = llm.cache.get(key)
        if cached is not None:
            _apply_judgment(prof, cached)
        else:
            pending.append((prof, key))

    quota_gone = False
    progress = tqdm(total=len(pending), desc="   Gemini scoring", unit="prof", leave=False, disable=None)
    for batch in chunks(pending, batch_size):
        if not quota_gone:
            try:
                _judge_with_split(profile, profile_block, batch, llm)
            except QuotaExhaustedError:
                quota_gone = True
                log.warning("   ! Gemini daily quota is used up. Remaining professors get keyword scores. "
                            "Run again tomorrow: finished scores are cached and will be reused.")
        if quota_gone:
            for prof, _ in batch:
                if not prof.scored_by:
                    _apply_keyword_score(profile, prof, "keyword (Gemini quota used up)")
        progress.update(len(batch))
    progress.close()


def _judge_with_split(profile: ResearchProfile, profile_block: str, batch: list[tuple[Professor, str]], llm) -> None:
    """Score a batch; if Gemini fails on it, split it in half and try again."""
    try:
        _judge_batch(profile_block, batch, llm)
    except QuotaExhaustedError:
        raise
    except LLMError as exc:
        if len(batch) > 1:
            middle = len(batch) // 2
            _judge_with_split(profile, profile_block, batch[:middle], llm)
            _judge_with_split(profile, profile_block, batch[middle:], llm)
            return
        prof = batch[0][0]
        log.warning("   ! Gemini could not score %s (%s); using a keyword score.", prof.name, exc)
        _apply_keyword_score(profile, prof, "keyword (Gemini error)")


def _apply_judgment(prof: Professor, data: dict) -> None:
    score = max(0, min(100, int(data.get("score", 0))))
    prof.llm_score = score
    prof.match_level = level_for_score(score)       # keep level consistent with the score
    prof.matching_areas = clean_list(data.get("matching_areas", []), max_items=5)
    prof.reason = (data.get("reason") or "").strip()
    prof.talking_point = (data.get("talking_point") or "").strip() if score >= 50 else ""
    prof.scored_by = "gemini"


def _judge_batch(profile_block: str, batch: list[tuple[Professor, str]], llm) -> None:
    blocks = "\n".join(_professor_block(i, prof) for i, (prof, _) in enumerate(batch, start=1))
    prompt = JUDGE_PROMPT.format(profile=profile_block, professors=blocks)
    result = llm.generate_json(prompt, JudgeBatch, system=JUDGE_SYSTEM)
    by_id = {j.professor_id: j for j in result.results}
    missing = []
    for i, (prof, key) in enumerate(batch, start=1):
        judgment = by_id.get(i)
        if judgment is None:
            missing.append((prof, key))
            continue
        data = judgment.model_dump()
        llm.cache.set(key, data)
        _apply_judgment(prof, data)
    if missing and len(missing) < len(batch):
        for item in missing:            # ask again one by one for anything the model skipped
            _judge_batch(profile_block, [item], llm)
    elif missing:
        raise LLMError("Gemini returned no usable scores for this batch")


# --------------------------------------------------------------------------- ranking
def rank_professors(profile: ResearchProfile, professors: list[Professor], llm, matching_cfg: dict
                    ) -> tuple[list[Professor], list[Professor], dict]:
    """Score everyone, then return (kept, excluded, info)."""
    info: dict = {}
    if not professors:
        return [], [], info
    # Without any research text nobody can judge the match. Asking Gemini would only cost tokens and
    # return a guess, so these professors are listed separately for you to check by hand.
    everyone = professors
    if llm is not None:
        professors = [p for p in everyone if p.has_research_info()]
        for prof in everyone:
            if not prof.has_research_info():
                prof.llm_score, prof.match_level, prof.scored_by = 0, "None", "not judged (no research info)"
                prof.reason = "No research text was found, so the match could not be judged."
    unknown = [p for p in everyone if not p.has_research_info()] if llm is not None else []
    if not professors:
        info.update(judged=0, skipped_low_similarity=0, similarity_method="-")
        return [], unknown, info
    info["similarity_method"] = add_semantic_similarity(profile, professors, llm)

    # Only the most similar professors go to the (slower, quota-limited) LLM judge.
    limit = int(matching_cfg.get("max_llm_candidates", 300) or 0)
    ordered = sorted(professors, key=lambda p: p.semantic_similarity or 0.0, reverse=True)
    to_judge = ordered if (llm is None or not limit) else ordered[:limit]
    skipped = ordered[len(to_judge):]
    for prof in skipped:
        prof.llm_score, prof.match_level, prof.scored_by = 0, "None", "not judged (low similarity)"
        prof.reason = "Lowest semantic similarity; skipped to save API quota."
    judge_professors(profile, to_judge, llm, int(matching_cfg.get("judge_batch_size", 10)))

    sims = [p.semantic_similarity for p in professors if p.semantic_similarity is not None]
    low, high = (min(sims), max(sims)) if sims else (0.0, 0.0)
    w_llm = float(matching_cfg.get("llm_weight", 1.0))
    w_sem = float(matching_cfg.get("semantic_weight", 0.0))
    total_w = (w_llm + w_sem) or 1.0
    for prof in professors:
        sim = prof.semantic_similarity or 0.0
        # similarity rescaled to 0-100 within this run (only matters if semantic_weight > 0)
        prof.semantic_score = round(100 * (sim - low) / (high - low), 1) if high - low > 1e-9 else 50.0
        prof.final_score = round((w_llm * (prof.llm_score or 0) + w_sem * prof.semantic_score) / total_w, 1)
        prof.match_level = level_for_score(prof.final_score)      # level always agrees with the score

    threshold = float(matching_cfg.get("min_alignment_score", 50))
    order = lambda p: (-p.final_score, -(p.semantic_similarity or 0.0), p.name.lower())  # noqa: E731
    kept = sorted([p for p in professors if p.final_score >= threshold], key=order)
    excluded = sorted([p for p in professors if p.final_score < threshold], key=order)
    excluded += sorted(unknown, key=lambda p: p.name.lower())
    info["judged"] = len(to_judge)
    info["skipped_low_similarity"] = len(skipped)
    return kept, excluded, info
