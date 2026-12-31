import json
from collections.abc import Callable

import httpx2
import pytest
from fakes import DIM, make_settings

from app.ingest.embed import EmbeddingError, EmbeddingUnavailableError, OllamaEmbedder

pytestmark = pytest.mark.anyio


def make(
    model: str, handler: Callable[[httpx2.Request], httpx2.Response] | None = None
) -> tuple[OllamaEmbedder, list[dict[str, object]]]:
    bodies: list[dict[str, object]] = []

    def default(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        bodies.append(body)
        vector = [3.0, 4.0] + [0.0] * (DIM - 2)
        return httpx2.Response(200, json={"embeddings": [vector] * len(body["input"])})

    settings = make_settings(embedding_model=model, embedding_provider="ollama")
    return OllamaEmbedder(settings, httpx2.MockTransport(handler or default)), bodies


async def test_request_and_normalization() -> None:
    embedder, bodies = make("other")
    vectors = await embedder.embed_documents(["a", "b"], title="T")
    assert vectors[1][:2] == pytest.approx([0.6, 0.8])
    assert bodies == [{"model": "other", "input": ["a", "b"], "dimensions": DIM, "truncate": False}]


@pytest.mark.parametrize(
    ("model", "document", "query"),
    [
        ("embeddinggemma", "title: T | text: a", "task: search result | query: q"),
        ("qwen3-embedding:4b", "a", "q"),
    ],
)
async def test_prompt_formats(model: str, document: str, query: str) -> None:
    embedder, bodies = make(model)
    await embedder.embed_documents(["a"], title="T")
    await embedder.embed_query("q")
    assert [body["input"] for body in bodies] == [[document], [query]]


async def test_ollama_not_running_stops_the_job() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    embedder, _ = make("other", handler)
    with pytest.raises(EmbeddingUnavailableError, match="Ollama"):
        await embedder.embed_query("q")


@pytest.mark.parametrize(
    ("status", "expected", "message"),
    [(404, EmbeddingUnavailableError, "ollama pull other"), (400, EmbeddingError, "400")],
)
async def test_http_errors(status: int, expected: type[Exception], message: str) -> None:
    embedder, _ = make("other", lambda request: httpx2.Response(status, json={"error": "x"}))
    with pytest.raises(expected, match=message):
        await embedder.embed_query("q")


async def test_batches_are_limited_by_text_count() -> None:
    embedder, _ = make("other")
    assert [len(range(40)[s]) for s in embedder.batches(["x"] * 40)] == [16, 16, 8]
