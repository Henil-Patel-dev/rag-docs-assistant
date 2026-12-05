import json
from typing import Any

import httpx

from ragdocs.llm.base import ProviderError, ProviderRefusal

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_VERTEX_URL = "https://aiplatform.googleapis.com/v1/publishers/google"


def gemini_base_url_for_key(api_key: str) -> str:
    """Route AQ. Vertex Express keys to aiplatform.googleapis.com and AIza keys to AI Studio."""
    return GEMINI_VERTEX_URL if api_key.startswith("AQ.") else GEMINI_BASE_URL


def _strip_unsupported_schema_keys(node: Any) -> Any:
    """Strip JSON-Schema keywords rejected by Gemini responseSchema (e.g. additionalProperties)."""
    if isinstance(node, list):
        return [_strip_unsupported_schema_keys(item) for item in node]
    if isinstance(node, dict):
        return {
            k: _strip_unsupported_schema_keys(v)
            for k, v in node.items()
            if k not in ("additionalProperties", "title", "$schema")
        }
    return node


class GeminiProvider:
    """Google Gemini generateContent adapter over plain httpx (zero extra SDK dependency)."""

    name = "gemini"

    def __init__(
        self,
        model: str,
        api_key: str | None,
        client: httpx.Client | None = None,
    ):
        if not api_key:
            raise ProviderError("GEMINI_API_KEY is not set")
        self.model = model
        self.api_key = api_key
        self.client = client or httpx.Client(
            base_url=gemini_base_url_for_key(api_key),
            timeout=120,
        )

    def _generate(
        self,
        system: str,
        user: str,
        schema: dict[str, Any] | None = None,
    ) -> str:
        generation_config: dict[str, Any] = {}
        if schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = _strip_unsupported_schema_keys(schema)

        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
        }
        if generation_config:
            body["generationConfig"] = generation_config

        try:
            response = self.client.post(
                f"/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json=body,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise ProviderError(f"gemini error {e.response.status_code}") from e
        except httpx.HTTPError as e:
            raise ProviderError("gemini unreachable") from e

        payload = response.json()
        feedback = payload.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            raise ProviderRefusal(f"prompt blocked: {feedback['blockReason']}")

        candidates = payload.get("candidates") or []
        if not candidates:
            raise ProviderError("gemini returned no candidates")

        top = candidates[0]
        finish_reason = top.get("finishReason", "")
        if finish_reason in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "SPII"):
            raise ProviderRefusal(f"model declined: {finish_reason}")

        parts = (top.get("content") or {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise ProviderError("gemini returned empty content")
        return text

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        text = self._generate(system, user, schema=schema)
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ProviderError("gemini returned non-JSON despite responseSchema") from e

    def complete_text(self, system: str, user: str) -> str:
        return self._generate(system, user)
