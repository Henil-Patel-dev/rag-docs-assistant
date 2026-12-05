import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ragdocs.db import connect, migrate
from ragdocs.embeddings import Embedder, get_embedder
from ragdocs.ingest import SourceDocument, ingest
from ragdocs.answer import answer_question
from ragdocs.config import settings
from ragdocs.llm.base import LLMProvider, ProviderError
from ragdocs.llm.factory import get_provider
from ragdocs.llm.fixture import FixtureMissingError
from ragdocs.retrieval import Mode, search


@asynccontextmanager
async def lifespan(_: FastAPI):
    with connect() as conn:
        migrate(conn)
    yield


app = FastAPI(title="rag-docs-assistant", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.allowed_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class DocumentIn(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=500_000)
    title: str | None = None


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=500)
    prune: bool = False


_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def enforce_rate_limit(req: Request) -> None:
    """Simple per-IP sliding-window guard for public demo ask endpoints."""
    if settings.rate_limit_rpm <= 0:
        return
    ip = req.headers.get("x-forwarded-for", "").split(",")[0].strip() or (req.client.host if req.client else "unknown")
    now = time.monotonic()
    bucket = _rate_buckets[ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= settings.rate_limit_rpm:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again in a minute.")
    bucket.append(now)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest")
def ingest_documents(request: IngestRequest, embedder: Embedder = Depends(get_embedder)) -> dict:
    if not settings.allow_ingest:
        raise HTTPException(status_code=403, detail="Public ingestion is disabled in demo mode")
    docs = [SourceDocument(d.source, d.text, d.title) for d in request.documents]
    with connect() as conn:
        return asdict(ingest(conn, docs, embedder, prune=request.prune))


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"


@app.post("/search")
def search_chunks(request: SearchRequest, embedder: Embedder = Depends(get_embedder)) -> dict:
    with connect() as conn:
        hits = search(conn, embedder, request.query, request.top_k, request.mode)
    return {"query": request.query, "mode": request.mode, "hits": [asdict(h) for h in hits]}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.post("/ask", dependencies=[Depends(enforce_rate_limit)])
def ask(request: AskRequest, embedder: Embedder = Depends(get_embedder), provider: LLMProvider = Depends(get_provider)) -> dict:
    with connect() as conn:
        hits = search(conn, embedder, request.question, top_k=settings.context_chunks)
    try:
        result = answer_question(request.question, hits, provider, settings.abstain_below_similarity)
    except FixtureMissingError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ProviderError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return {"question": request.question, "provider": provider.name, **asdict(result)}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/ask/stream", dependencies=[Depends(enforce_rate_limit)])
def ask_stream(
    request: AskRequest,
    embedder: Embedder = Depends(get_embedder),
    provider: LLMProvider = Depends(get_provider),
) -> StreamingResponse:
    def generate():
        with connect() as conn:
            hits = search(conn, embedder, request.question, top_k=settings.context_chunks)

        best_similarity = max((h.similarity or 0.0 for h in hits), default=0.0)
        yield _sse(
            "retrieval",
            {
                "hits": [asdict(h) for h in hits],
                "best_similarity": round(best_similarity, 4),
                "threshold": settings.abstain_below_similarity,
            },
        )
        try:
            result = answer_question(request.question, hits, provider, settings.abstain_below_similarity)
        except (FixtureMissingError, ProviderError) as e:
            yield _sse("error", {"detail": str(e)})
            return
        yield _sse("answer", {"question": request.question, "provider": provider.name, **asdict(result)})

    return StreamingResponse(generate(), media_type="text/event-stream")
