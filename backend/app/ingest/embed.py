"""Embeddings from Gemini or a local Ollama model."""

import asyncio
import logging
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterator

import httpx2
from google import genai
from google.genai import errors, types

from app.config import Settings
from app.ingest.chunk import estimate_tokens
from app.ingest.ratelimit import RateLimiter

logger = logging.getLogger(__name__)

MAX_TEXTS_PER_REQUEST = 100
MAX_ATTEMPTS = 6
MAX_BACKOFF_SECONDS = 60.0
REQUEST_TIMEOUT_MS = 60_000
RETRY_CODES = {429, 500, 502, 503, 504}

OLLAMA_TIMEOUT_SECONDS = 120.0  # includes loading the model


class EmbeddingError(Exception):
    """Embedding failed. The message is safe to show to the user."""


class EmbeddingUnavailableError(EmbeddingError):
    """Nothing more can be embedded for now, so callers should stop."""


class Embedder(ABC):
    """Turns texts into unit-length vectors. Vectors from different models can't be compared."""

    max_batch_tokens: int
    max_batch_texts: int

    def __init__(self, settings: Settings) -> None:
        self.model = settings.embedding_model
        self._dim = settings.embedding_dim

    @abstractmethod
    async def embed_documents(self, texts: list[str], title: str) -> list[list[float]]:
        """Embed one batch of chunks from the same document."""

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]: ...

    def batches(self, texts: list[str]) -> Iterator[slice]:
        """Slices of `texts` that each fit in one request."""
        start = tokens = 0
        for i, text in enumerate(texts):
            size = estimate_tokens(text)
            full = tokens + size > self.max_batch_tokens or i - start >= self.max_batch_texts
            if i > start and full:
                yield slice(start, i)
                start, tokens = i, 0
            tokens += size
        if texts:
            yield slice(start, len(texts))

    def _normalized(self, vectors: list[list[float]], expected: int) -> list[list[float]]:
        if len(vectors) != expected or any(len(vector) != self._dim for vector in vectors):
            raise EmbeddingError("The embedding model returned an unexpected result.")
        return [_normalize(vector) for vector in vectors]


class GeminiEmbedder(Embedder):
    def __init__(
        self,
        client: genai.Client,
        settings: Settings,
        limiter: RateLimiter,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(settings)
        self.max_batch_tokens = limiter.tpm // 4
        self.max_batch_texts = min(MAX_TEXTS_PER_REQUEST, limiter.rpm)
        self._client = client
        self._limiter = limiter
        self._sleep = sleep

    async def embed_documents(self, texts: list[str], title: str) -> list[list[float]]:
        return await self._embed(texts, "RETRIEVAL_DOCUMENT", title)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "RETRIEVAL_QUERY"))[0]

    async def _embed(
        self, texts: list[str], task_type: str, title: str | None = None
    ) -> list[list[float]]:
        tokens = sum(estimate_tokens(text) for text in texts)
        config = types.EmbedContentConfig(
            task_type=task_type, title=title, output_dimensionality=self._dim
        )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            # Google doesn't say how batches count, so assume one request per text.
            await self._limiter.acquire(tokens, requests=len(texts))
            wait = min(2.0**attempt, MAX_BACKOFF_SECONDS)
            try:
                response = await self._client.aio.models.embed_content(
                    model=self.model, contents=list(texts), config=config
                )
                vectors = [item.values or [] for item in response.embeddings or []]
                return self._normalized(vectors, len(texts))
            except errors.APIError as exc:
                if _is_daily_quota(exc):
                    raise EmbeddingUnavailableError(
                        "Today's free Gemini quota is used up. Try again tomorrow."
                    ) from exc
                if exc.code not in RETRY_CODES:
                    raise EmbeddingError(f"Gemini rejected the request ({exc.code}).") from exc
                wait = max(wait, _server_delay(exc))
                reason = str(exc.code)
            except httpx2.TransportError as exc:
                reason = type(exc).__name__
            if attempt < MAX_ATTEMPTS:
                logger.warning("Embedding attempt %d failed (%s), retrying", attempt, reason)
                await self._sleep(wait + random.uniform(0, wait / 4))
        raise EmbeddingError("Gemini is busy or unreachable. Try again later.")


class OllamaEmbedder(Embedder):
    """A local model. There is no quota, so no throttling or retries.

    Qwen3-Embedding gets plain questions on purpose: its recommended "Instruct:" prefix cut
    top-3 accuracy from 67% to 35% on our stories.
    """

    max_batch_tokens = 16_000
    max_batch_texts = 16

    def __init__(
        self, settings: Settings, transport: httpx2.AsyncBaseTransport | None = None
    ) -> None:
        super().__init__(settings)
        self._url = settings.ollama_url
        self._transport = transport

    async def embed_documents(self, texts: list[str], title: str) -> list[list[float]]:
        if self.model.startswith("embeddinggemma"):
            texts = [f"title: {title} | text: {text}" for text in texts]
        return await self._embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        if self.model.startswith("embeddinggemma"):
            text = f"task: search result | query: {text}"
        return (await self._embed([text]))[0]

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        # truncate=False turns text that is too long into an error instead of cutting it.
        body = {"model": self.model, "input": texts, "dimensions": self._dim, "truncate": False}
        try:
            async with httpx2.AsyncClient(
                base_url=self._url, timeout=OLLAMA_TIMEOUT_SECONDS, transport=self._transport
            ) as client:
                response = await client.post("/api/embed", json=body)
        except httpx2.TransportError as exc:
            raise EmbeddingUnavailableError("Ollama is not responding. Is it running?") from exc
        if response.status_code == 404:
            raise EmbeddingUnavailableError(
                f"The local model is missing. Run: ollama pull {self.model}"
            )
        if response.status_code != 200:
            raise EmbeddingError(f"Ollama rejected the request ({response.status_code}).")
        return self._normalized(response.json().get("embeddings") or [], len(texts))


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(settings)
    client = genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )
    return GeminiEmbedder(
        client, settings, RateLimiter(settings.embed_tpm_limit, settings.embed_rpm_limit)
    )


def _normalize(vector: list[float]) -> list[float]:
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise EmbeddingError("The embedding model returned an empty result.")
    return [value / length for value in vector]


def _error_details(exc: errors.APIError) -> list[dict[str, object]]:
    body = exc.details if isinstance(exc.details, dict) else {}
    error = body.get("error", body)
    details = error.get("details") if isinstance(error, dict) else None
    return [d for d in details if isinstance(d, dict)] if isinstance(details, list) else []


def _is_daily_quota(exc: errors.APIError) -> bool:
    return exc.code == 429 and any(
        "PerDay" in str(detail.get("violations", "")) for detail in _error_details(exc)
    )


def _server_delay(exc: errors.APIError) -> float:
    """Seconds Google asked us to wait (`"retryDelay": "34s"`), or 0."""
    for detail in _error_details(exc):
        try:
            seconds = float(str(detail["retryDelay"]).removesuffix("s"))
        except (KeyError, ValueError):
            continue
        return min(max(seconds, 0.0), MAX_BACKOFF_SECONDS)
    return 0.0
