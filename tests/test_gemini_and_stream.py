import json
from contextlib import nullcontext

import httpx
import pytest
from fastapi.testclient import TestClient

from ragdocs import api as api_mod
from ragdocs.answer import _schema
from ragdocs.config import Settings
from ragdocs.llm.base import ProviderError, ProviderRefusal
from ragdocs.llm.factory import build_provider
from ragdocs.llm.gemini_provider import (
    GEMINI_BASE_URL,
    GEMINI_VERTEX_URL,
    GeminiProvider,
    _strip_unsupported_schema_keys,
    gemini_base_url_for_key,
)
from ragdocs.retrieval import Hit


def test_strip_unsupported_schema_keys_removes_additional_properties():
    cleaned = _strip_unsupported_schema_keys(_schema())
    serialized = json.dumps(cleaned)
    assert "additionalProperties" not in serialized
    assert "answerable" in cleaned["properties"]


def test_gemini_provider_parses_structured_json_and_uses_header_auth():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "answerable": True,
                                            "answer": "Primary caregivers get 20 weeks [1].",
                                            "citations": [1],
                                        }
                                    )
                                }
                            ]
                        },
                    }
                ]
            },
        )

    client = httpx.Client(base_url="https://example.test/v1beta", transport=httpx.MockTransport(handler))
    provider = GeminiProvider(model="gemini-2.5-flash", api_key="test-key", client=client)
    out = provider.complete_json("sys", "user", _schema())

    assert out["answerable"] is True
    assert out["citations"] == [1]
    assert captured["headers"]["x-goog-api-key"] == "test-key"
    assert captured["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert "additionalProperties" not in json.dumps(captured["body"]["generationConfig"]["responseSchema"])


def test_gemini_provider_maps_safety_blocks_to_refusal_and_http_errors():
    safety_client = httpx.Client(
        base_url="https://example.test/v1beta",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY"}]})
        ),
    )
    with pytest.raises(ProviderRefusal):
        GeminiProvider("gemini-2.5-flash", "k", client=safety_client).complete_text("s", "u")

    err_client = httpx.Client(
        base_url="https://example.test/v1beta",
        transport=httpx.MockTransport(lambda _: httpx.Response(429, text="rate limited")),
    )
    with pytest.raises(ProviderError, match="429"):
        GeminiProvider("gemini-2.5-flash", "k", client=err_client).complete_text("s", "u")


def test_factory_builds_gemini_provider():
    provider = build_provider(Settings(llm_provider="gemini", gemini_api_key="abc"))
    assert provider.name == "gemini"


def test_ask_stream_emits_retrieval_and_verified_answer_sse_events(monkeypatch, embedder):
    fake_hits = [
        Hit(
            chunk_id=42,
            source="leave-policy.md",
            title="Leave",
            heading="Leave policy > Parental leave",
            content="Primary caregivers receive 20 weeks.",
            score=0.032,
            ranks={"vector": 1, "keyword": 1},
            similarity=0.84,
        )
    ]

    class StubProvider:
        name = "stub-gemini"

        def complete_json(self, system, user, schema):
            return {"answerable": True, "answer": "Primary caregivers receive 20 weeks [1].", "citations": [1]}

        def complete_text(self, system, user):
            return ""

    monkeypatch.setattr(api_mod, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(api_mod, "search", lambda conn, emb, q, top_k=5: fake_hits)
    api_mod.app.dependency_overrides[api_mod.get_embedder] = lambda: embedder
    api_mod.app.dependency_overrides[api_mod.get_provider] = lambda: StubProvider()

    try:
        client = TestClient(api_mod.app, raise_server_exceptions=True)
        resp = client.post("/ask/stream", json={"question": "How long is parental leave?"})
    finally:
        api_mod.app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert "event: retrieval" in resp.text
    assert "event: answer" in resp.text
    assert '"chunk_id": 42' in resp.text
    assert '"abstained": false' in resp.text


def test_gemini_base_url_routes_aq_keys_to_vertex_express():
    assert gemini_base_url_for_key("AQ.Ab8RN6demo") == GEMINI_VERTEX_URL
    assert gemini_base_url_for_key("AIzaSyDemoKey") == GEMINI_BASE_URL


def test_ask_rate_limit_blocks_excessive_requests(monkeypatch, embedder):
    class StubProvider:
        name = "stub"

        def complete_json(self, system, user, schema):
            return {"answerable": False, "answer": "", "citations": []}

        def complete_text(self, system, user):
            return ""

    api_mod._rate_buckets.clear()
    monkeypatch.setattr(api_mod.settings, "rate_limit_rpm", 2)
    monkeypatch.setattr(api_mod, "connect", lambda: nullcontext(object()))
    monkeypatch.setattr(api_mod, "search", lambda conn, emb, q, top_k=5: [])
    api_mod.app.dependency_overrides[api_mod.get_embedder] = lambda: embedder
    api_mod.app.dependency_overrides[api_mod.get_provider] = lambda: StubProvider()

    try:
        client = TestClient(api_mod.app)
        assert client.post("/ask", json={"question": "q1"}).status_code == 200
        assert client.post("/ask", json={"question": "q2"}).status_code == 200
        assert client.post("/ask", json={"question": "q3"}).status_code == 429
    finally:
        api_mod.app.dependency_overrides.clear()
        api_mod._rate_buckets.clear()


def test_gemini_embedder_sends_384_dim_and_task_type():
    from ragdocs.embeddings import GeminiEmbedder

    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append({"url": str(request.url), "body": json.loads(request.content)})
        return httpx.Response(200, json={"embedding": {"values": [0.1] * 384}})

    client = httpx.Client(base_url="https://example.test", transport=httpx.MockTransport(handler))
    emb = GeminiEmbedder(api_key="AQ.test", model="gemini-embedding-001", dim=384, client=client)

    doc_vecs = emb.embed_documents(["hello"])
    q_vec = emb.embed_query("hi")

    assert len(doc_vecs[0]) == 384 and len(q_vec) == 384
    assert calls[0]["body"]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert calls[1]["body"]["taskType"] == "RETRIEVAL_QUERY"
    assert calls[0]["body"]["outputDimensionality"] == 384
