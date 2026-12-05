from functools import lru_cache
from typing import Protocol, Sequence

import httpx

from ragdocs.config import settings
from ragdocs.llm.gemini_provider import gemini_base_url_for_key


class Embedder(Protocol):
    model: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """Local ONNX embeddings (ADR-0002). BGE models expect a query instruction prefix, which
    fastembed's query_embed applies, so queries and passages go through different methods."""

    def __init__(self, model: str = settings.embedding_model, dim: int = settings.embedding_dim):
        from fastembed import TextEmbedding

        self.model = model
        self.dim = dim
        self._model = TextEmbedding(model_name=model)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed([text]))).tolist()


class GeminiEmbedder:
    """Lightweight REST embedder (384-dim MRL) for low-RAM cloud hosts."""

    def __init__(
        self,
        api_key: str | None = settings.gemini_api_key,
        model: str = settings.gemini_embedding_model,
        dim: int = settings.embedding_dim,
        client: httpx.Client | None = None,
    ):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when embedding_provider=gemini")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.client = client or httpx.Client(
            base_url=gemini_base_url_for_key(api_key),
            timeout=60,
        )

    def _embed_one(self, text: str, task_type: str) -> list[float]:
        resp = self.client.post(
            f"/models/{self.model}:embedContent",
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            json={
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": self.dim,
            },
        )
        resp.raise_for_status()
        return resp.json()["embedding"]["values"]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t, "RETRIEVAL_DOCUMENT") for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text, "RETRIEVAL_QUERY")


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    if settings.embedding_provider == "gemini":
        return GeminiEmbedder()
    return FastEmbedder()
