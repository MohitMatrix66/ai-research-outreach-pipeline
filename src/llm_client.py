"""Gemini API wrapper.

What it adds on top of the google-genai SDK:
* Structured JSON output validated with Pydantic (generate_json).
* Batch embeddings for semantic similarity (embed).
* A disk cache, so re-running never pays twice for the same question.
* A client-side rate limiter (requests per minute) for the free tier.
* Retries with back-off on rate limits and server errors.
* Automatic switch to a fallback model when the daily free quota of the main model runs out.
* Uses the Interactions API (Google's recommended API since 2026); falls back to the older
  generateContent API automatically if a request shape is rejected.
"""

from __future__ import annotations

import logging
import random
import re
import time
from collections import deque
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .utils import JsonCache, chunks, sha256

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """A Gemini call failed and retrying did not help."""


class QuotaExhaustedError(LLMError):
    """The daily free-tier quota is used up for every configured model."""


def inline_json_schema(schema: dict) -> dict:
    """Pydantic stores nested models under "$defs" and links them with "$ref".
    Inline them so the schema is self-contained, which every Gemini model accepts."""
    defs = schema.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                target = resolve(defs[node["$ref"].split("/")[-1]])
                extra = {k: resolve(v) for k, v in node.items() if k != "$ref"}
                return {**target, **extra}
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


def _short(message: str, limit: int = 300) -> str:
    message = " ".join(str(message).split())
    return message if len(message) <= limit else message[:limit] + " ..."


def _retry_delay_seconds(message: str) -> float | None:
    """Gemini's 429 errors say how long to wait, e.g. "retryDelay': '34s'" or "retry in 12.5s"."""
    m = re.search(r"retry(?:Delay)?['\"]?\s*[:=]?\s*['\"]?(?:in\s+)?(\d+(?:\.\d+)?)\s*s", message, re.I)
    return min(120.0, float(m.group(1)) + 1.0) if m else None


def _is_daily_quota(message: str) -> bool:
    return bool(re.search(r"per\s*day|perday|daily", message, re.I))


def _is_network_error(exc: Exception) -> bool:
    try:
        import httpx2
        if isinstance(exc, httpx2.TransportError):
            return True
    except ImportError:  # pragma: no cover
        pass
    try:
        import httpx
        if isinstance(exc, httpx.TransportError):
            return True
    except ImportError:
        pass
    return isinstance(exc, (ConnectionError, TimeoutError))


def _error_info(exc: Exception) -> tuple[int | None, str, bool]:
    """(HTTP status, message, is_network_problem) for errors from either Gemini API.

    generateContent / embeddings raise google.genai.errors.APIError (with .code);
    the Interactions API raises its own classes (with .status_code)."""
    from google.genai import errors

    if isinstance(exc, errors.APIError):
        return int(getattr(exc, "code", 0) or 0), str(exc), False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status, f"{exc} {getattr(exc, 'body', '') or ''}", False
    if type(exc).__name__ in ("APIConnectionError", "APITimeoutError") or _is_network_error(exc):
        return None, str(exc), True
    return None, str(exc), False


class LLMClient:
    def __init__(self, api_key: str, llm_cfg: dict, cache: JsonCache, http_client: Any = None):
        from google import genai
        from google.genai import types

        self._types = types
        http_options = types.HttpOptions(
            timeout=int(float(llm_cfg.get("timeout_seconds", 180)) * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),   # retries are handled below
            httpx_client=http_client,                            # only set by the tests
        )
        self.client = genai.Client(api_key=api_key, http_options=http_options)
        self.api = llm_cfg.get("api", "interactions")
        self.models = [m for m in (llm_cfg.get("model"), llm_cfg.get("fallback_model")) if m]
        if not self.models:
            raise ValueError("config.yaml: llm.model is empty")
        self.model_index = 0
        self.embedding_model = llm_cfg.get("embedding_model", "gemini-embedding-001")
        self.embedding_dims = int(llm_cfg.get("embedding_dimensions", 768) or 0)
        temperature = llm_cfg.get("temperature")
        self.temperature = float(temperature) if temperature not in (None, "") else None
        self.thinking_level = llm_cfg.get("thinking_level") or None
        self.max_retries = int(llm_cfg.get("max_retries", 6))
        self.rpm = max(1, int(llm_cfg.get("requests_per_minute", 10)))
        self.cache = cache
        self._recent_calls: deque[float] = deque()
        self.stats = {"calls": 0, "cache_hits": 0, "tokens": 0, "retries": 0, "embedding_calls": 0,
                      "tokens_by_step": {}}

    @property
    def model(self) -> str:
        return self.models[self.model_index]

    # ------------------------------------------------------------------ rate limiting
    def _wait_for_slot(self) -> None:
        """Never send more than `requests_per_minute` calls in any 60-second window."""
        while True:
            now = time.monotonic()
            while self._recent_calls and now - self._recent_calls[0] >= 60:
                self._recent_calls.popleft()
            if len(self._recent_calls) < self.rpm:
                self._recent_calls.append(now)
                return
            wait = 60 - (now - self._recent_calls[0]) + 0.1
            log.debug("Rate limiter: waiting %.1fs", wait)
            time.sleep(max(wait, 0.1))

    # ------------------------------------------------------------------ text generation
    def _raw_generate(self, prompt: str, schema: dict, system: str | None) -> tuple[str, int]:
        if self.api == "interactions":
            body: dict[str, Any] = {
                "model": self.model,
                "input": prompt,
                "store": False,   # do not keep your resume / prompts on Google's servers
                "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
            }
            generation_config: dict[str, Any] = {}
            if self.temperature is not None:
                generation_config["temperature"] = self.temperature
            if self.thinking_level:
                generation_config["thinking_level"] = self.thinking_level
            if generation_config:
                body["generation_config"] = generation_config
            if system:
                body["system_instruction"] = system
            result = self.client.interactions.create(**body)
            text = getattr(result, "output_text", None) or ""
            usage = getattr(result, "usage", None)
            tokens = getattr(usage, "total_tokens", 0) or 0
            if not text:
                raise LLMError(f"Empty answer from Gemini (status={getattr(result, 'status', '?')})")
            return text, int(tokens)

        t = self._types
        config = t.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=self.temperature,
            system_instruction=system or None,
            thinking_config=t.ThinkingConfig(thinking_level=self.thinking_level) if self.thinking_level else None,
        )
        result = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
        text = result.text or ""
        usage = getattr(result, "usage_metadata", None)
        tokens = getattr(usage, "total_token_count", 0) or 0
        if not text:
            raise LLMError("Empty answer from Gemini")
        return text, int(tokens)

    def _call_with_retries(self, prompt: str, schema: dict, system: str | None) -> str:
        attempt = 0
        switched_api = False
        empty_answers = 0
        while True:
            self._wait_for_slot()
            try:
                self.stats["calls"] += 1
                text, tokens = self._raw_generate(prompt, schema, system)
                self.stats["tokens"] += tokens
                return text
            except LLMError:                                  # empty answer: try again briefly
                empty_answers += 1
                if empty_answers > 2:
                    raise
                wait = 2.0
            except Exception as exc:
                code, message, network = _error_info(exc)
                if code is None and not network:
                    raise                                     # a bug, not an API problem
                if network:
                    wait = min(60.0, 3.0 * 2 ** attempt)
                elif code == 429:
                    if _is_daily_quota(message):
                        if self.model_index + 1 < len(self.models):
                            log.warning("   ! Daily free quota used up for %s; switching to %s.",
                                        self.model, self.models[self.model_index + 1])
                            self.model_index += 1
                            continue
                        raise QuotaExhaustedError(
                            "The daily Gemini quota is used up for: " + ", ".join(self.models)) from exc
                    wait = _retry_delay_seconds(message) or min(60.0, 5.0 * 2 ** attempt)
                elif code in (408, 500, 502, 503, 504):
                    wait = min(60.0, 3.0 * 2 ** attempt)
                elif code in (401, 403):
                    raise LLMError("Gemini rejected the API key (HTTP %d). Check GEMINI_API_KEY in your "
                                   ".env file. Details: %s" % (code, _short(message))) from exc
                elif code in (400, 404) and self.model in message and "not found" in message.lower():
                    if self.model_index + 1 < len(self.models):
                        log.warning("   ! Model %s is not available for your key; switching to %s.",
                                    self.model, self.models[self.model_index + 1])
                        self.model_index += 1
                        continue
                    raise LLMError(f"Model '{self.model}' is not available for your API key. Run "
                                   "`python check_setup.py` to list your models, then update "
                                   "llm.model in config.yaml.") from exc
                elif code == 400 and self.thinking_level and "think" in message.lower():
                    log.warning("   ! %s does not accept thinking_level=%s; continuing without it.",
                                self.model, self.thinking_level)
                    self.thinking_level = None
                    continue
                elif code in (400, 404, 422) and self.api == "interactions" and not switched_api:
                    log.warning("   ! Interactions API request was rejected (%s). Switching to the "
                                "generateContent API.", _short(message, 160))
                    self.api = "generate_content"
                    switched_api = True
                    continue
                else:
                    raise LLMError(f"Gemini API error {code}: {_short(message)}") from exc

            attempt += 1
            if attempt > self.max_retries:
                raise LLMError(f"Gemini call still failing after {self.max_retries} retries.")
            self.stats["retries"] += 1
            wait += random.uniform(0, 1.0)
            log.info("   ... Gemini is busy or rate-limited, retrying in %.0fs", wait)
            time.sleep(wait)

    @staticmethod
    def _parse(text: str, schema_model: Type[T]) -> T:
        try:
            return schema_model.model_validate_json(text)
        except ValidationError:
            match = re.search(r"\{.*\}", text, re.S)   # rescue JSON wrapped in prose/code fences
            if match:
                try:
                    return schema_model.model_validate_json(match.group(0))
                except ValidationError as exc:
                    raise LLMError(f"Gemini returned JSON in the wrong shape: {_short(str(exc), 200)}") from exc
            raise LLMError("Gemini did not return JSON")

    def generate_json(self, prompt: str, schema_model: Type[T], system: str | None = None,
                      cache_key: str | None = None) -> T:
        """Ask Gemini and get back a validated Pydantic object."""
        if cache_key:
            cached = self.cache.get(cache_key)
            if cached is not None:
                try:
                    obj = schema_model.model_validate(cached)
                    self.stats["cache_hits"] += 1
                    return obj
                except ValidationError:
                    pass
        schema = inline_json_schema(schema_model.model_json_schema())
        tokens_before = self.stats["tokens"]
        try:
            obj = self._parse(self._call_with_retries(prompt, schema, system), schema_model)
        except QuotaExhaustedError:
            raise
        except LLMError as first_error:
            if "wrong shape" not in str(first_error) and "did not return JSON" not in str(first_error):
                raise
            obj = self._parse(self._call_with_retries(prompt, schema, system), schema_model)  # one retry
        finally:
            steps = self.stats["tokens_by_step"]
            step = schema_model.__name__
            steps[step] = steps.get(step, 0) + self.stats["tokens"] - tokens_before
        if cache_key:
            self.cache.set(cache_key, obj.model_dump())
        return obj

    # ------------------------------------------------------------------ embeddings
    def embed(self, texts: list[str], batch_size: int = 50) -> list[list[float]]:
        """One embedding vector per text (cached)."""
        out: list[list[float] | None] = [None] * len(texts)
        todo: list[tuple[int, str, str]] = []
        for i, text in enumerate(texts):
            text = (text or "").strip()[:6000] or "no information"
            key = sha256("embedding", self.embedding_model, str(self.embedding_dims), text)
            cached = self.cache.get(key)
            if cached is not None:
                out[i] = cached
                self.stats["cache_hits"] += 1
            else:
                todo.append((i, text, key))
        for group in chunks(todo, batch_size):
            vectors = self._embed_with_retries([t for _, t, _ in group])
            for (i, _, key), vec in zip(group, vectors):
                out[i] = vec
                self.cache.set(key, vec)
        return [v or [] for v in out]

    def _embed_with_retries(self, texts: list[str]) -> list[list[float]]:
        t = self._types
        kwargs: dict[str, Any] = {}
        if self.embedding_dims:
            kwargs["output_dimensionality"] = self.embedding_dims
        if "embedding-001" in self.embedding_model:
            kwargs["task_type"] = "SEMANTIC_SIMILARITY"
        config = t.EmbedContentConfig(**kwargs)
        for attempt in range(self.max_retries + 1):
            self._wait_for_slot()
            try:
                self.stats["embedding_calls"] += 1
                result = self.client.models.embed_content(model=self.embedding_model, contents=texts, config=config)
                vectors = [list(e.values or []) for e in (result.embeddings or [])]
                if len(vectors) != len(texts):
                    raise LLMError("Embedding count does not match the number of texts")
                return vectors
            except LLMError:
                raise
            except Exception as exc:
                code, message, network = _error_info(exc)
                if code is None and not network:
                    raise
                if code == 429 and _is_daily_quota(message):
                    raise QuotaExhaustedError("Daily embedding quota used up") from exc
                retryable = network or code in (408, 429, 500, 502, 503, 504)
                if not retryable or attempt == self.max_retries:
                    raise LLMError(f"Embedding error {code}: {_short(message)}") from exc
                wait = (_retry_delay_seconds(message) if code == 429 else None) or min(60.0, 3.0 * 2 ** attempt)
            self.stats["retries"] += 1
            time.sleep(wait + random.uniform(0, 1.0))
        raise LLMError("Embedding failed")  # pragma: no cover
