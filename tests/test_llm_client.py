"""LLMClient against the real google-genai SDK, with the network replaced by a fake transport.

This checks the exact request bodies we send and how we react to Gemini's errors, without an
API key or internet access.
"""

from __future__ import annotations

import json

import httpx2
import pytest
from pydantic import BaseModel

from src import llm_client as llm_module
from src.config import DEFAULTS
from src.llm_client import LLMClient, QuotaExhaustedError, inline_json_schema
from src.schemas import JudgeBatch
from src.utils import JsonCache


class Answer(BaseModel):
    ok: bool
    items: list[str]


def interaction_ok(text: str) -> httpx2.Response:
    return httpx2.Response(200, json={"id": "int_1", "status": "completed", "steps": [
        {"type": "model_output", "status": "done", "content": [{"type": "text", "text": text}]}],
        "usage": {"total_tokens": 42}})


def generate_ok(text: str) -> httpx2.Response:
    return httpx2.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                                                      "finishReason": "STOP"}],
                                      "usageMetadata": {"totalTokenCount": 7}})


def error(code: int, message: str, status: str = "ERROR") -> httpx2.Response:
    return httpx2.Response(code, json={"error": {"code": code, "message": message, "status": status}})


class FakeTransport:
    """Hands out the scripted responses in order and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        self.requests.append((str(request.url), body))
        item = self.responses.pop(0)
        return item(request) if callable(item) else item


def make_client(tmp_path, responses, **overrides):
    transport = FakeTransport(responses)
    cfg = {**DEFAULTS["llm"], **overrides}
    client = LLMClient("test-key", cfg, JsonCache(tmp_path / "llm"),
                       http_client=httpx2.Client(transport=httpx2.MockTransport(transport)))
    return client, transport


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)


def test_interactions_request_shape(tmp_path):
    client, transport = make_client(tmp_path, [interaction_ok('{"ok": true, "items": ["a"]}')])
    result = client.generate_json("Say hi", Answer, system="Be brief")
    assert result.ok and result.items == ["a"]
    url, body = transport.requests[0]
    assert url.endswith("/interactions")
    assert body["model"] == DEFAULTS["llm"]["model"]
    assert body["store"] is False
    assert body["system_instruction"] == "Be brief"
    assert body["generation_config"] == {"thinking_level": "low"}     # temperature left at the model default
    assert body["response_format"]["mime_type"] == "application/json"
    assert set(body["response_format"]["schema"]["properties"]) == {"ok", "items"}
    assert client.stats["tokens"] == 42


def test_schema_is_inlined():
    schema = inline_json_schema(JudgeBatch.model_json_schema())
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    item = schema["properties"]["results"]["items"]
    assert "score" in item["properties"] and item["properties"]["match_level"]["enum"][0] == "Strong"


def test_cache_prevents_second_call(tmp_path):
    client, transport = make_client(tmp_path, [interaction_ok('{"ok": true, "items": []}')])
    client.generate_json("Q", Answer, cache_key="k1")
    client.generate_json("Q", Answer, cache_key="k1")
    assert len(transport.requests) == 1 and client.stats["cache_hits"] == 1


def test_rate_limit_is_retried(tmp_path):
    client, transport = make_client(tmp_path, [
        error(429, "Resource exhausted. Please retry in 2s.", "RESOURCE_EXHAUSTED"),
        interaction_ok('{"ok": true, "items": []}')])
    assert client.generate_json("Q", Answer).ok
    assert len(transport.requests) == 2 and client.stats["retries"] == 1


def test_daily_quota_switches_to_fallback_model(tmp_path):
    client, transport = make_client(tmp_path, [
        error(429, "Quota exceeded, quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier", "RESOURCE_EXHAUSTED"),
        interaction_ok('{"ok": true, "items": []}')])
    client.generate_json("Q", Answer)
    assert transport.requests[1][1]["model"] == DEFAULTS["llm"]["fallback_model"]
    assert client.model == DEFAULTS["llm"]["fallback_model"]


def test_quota_exhausted_everywhere_raises(tmp_path):
    daily = error(429, "Quota exceeded: requests per day", "RESOURCE_EXHAUSTED")
    client, _ = make_client(tmp_path, [daily, daily])
    with pytest.raises(QuotaExhaustedError):
        client.generate_json("Q", Answer)


def test_unknown_model_switches_to_fallback(tmp_path):
    model = DEFAULTS["llm"]["model"]
    client, transport = make_client(tmp_path, [
        error(404, f"models/{model} is not found for API version v1", "NOT_FOUND"),
        interaction_ok('{"ok": false, "items": []}')])
    assert client.generate_json("Q", Answer).ok is False
    assert client.model == DEFAULTS["llm"]["fallback_model"]


def test_rejected_interactions_request_falls_back_to_generate_content(tmp_path):
    client, transport = make_client(tmp_path, [
        error(400, "Invalid JSON payload received. Unknown name 'response_format'", "INVALID_ARGUMENT"),
        generate_ok('{"ok": true, "items": ["x"]}')])
    assert client.generate_json("Q", Answer).items == ["x"]
    assert client.api == "generate_content"
    url, body = transport.requests[1]
    assert url.endswith(":generateContent")
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in body["generationConfig"]


def test_generate_content_mode_directly(tmp_path):
    client, transport = make_client(tmp_path, [generate_ok('{"ok": true, "items": []}')], api="generate_content")
    assert client.generate_json("Q", Answer, system="sys").ok
    assert transport.requests[0][1]["systemInstruction"]["parts"][0]["text"] == "sys"


def test_bad_api_key_message(tmp_path):
    client, _ = make_client(tmp_path, [error(403, "API key not valid", "PERMISSION_DENIED")])
    with pytest.raises(llm_module.LLMError, match="GEMINI_API_KEY"):
        client.generate_json("Q", Answer)


def test_embeddings_batch_and_cache(tmp_path):
    def embed_response(request):
        n = len(json.loads(request.content.decode())["requests"])
        return httpx2.Response(200, json={"embeddings": [{"values": [float(i), 1.0]} for i in range(n)]})

    client, transport = make_client(tmp_path, [embed_response])
    vectors = client.embed(["alpha", "beta", "gamma"])
    assert len(vectors) == 3 and vectors[2] == [2.0, 1.0]
    url, body = transport.requests[0]
    assert url.endswith(":batchEmbedContents")
    assert body["requests"][0]["taskType"] == "SEMANTIC_SIMILARITY"
    assert body["requests"][0]["outputDimensionality"] == 768
    assert client.embed(["alpha", "gamma"]) == [vectors[0], vectors[2]]   # from cache
    assert len(transport.requests) == 1
