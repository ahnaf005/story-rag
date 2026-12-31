import math
from typing import Any

import httpx2
import pytest
from fakes import DAILY_QUOTA, DIM, FakeGemini, api_error, embeddings, make_embedder

from app.ingest.embed import MAX_ATTEMPTS, EmbeddingError, EmbeddingUnavailableError

pytestmark = pytest.mark.anyio


async def test_documents_are_normalized_and_sent_with_title() -> None:
    gemini = FakeGemini()
    embedder, waits = make_embedder(gemini)
    vectors = await embedder.embed_documents(["a", "b"], title="The Chair")
    assert len(vectors) == 2
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])
    assert math.hypot(*vectors[0]) == pytest.approx(1)

    [call] = gemini.calls
    assert call["model"] == "fake-model"
    assert call["contents"] == ["a", "b"]
    assert call["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert call["config"].title == "The Chair"
    assert call["config"].output_dimensionality == DIM
    assert waits == []


async def test_query_uses_its_own_task_type() -> None:
    gemini = FakeGemini()
    embedder, _ = make_embedder(gemini)
    assert len(await embedder.embed_query("who?")) == DIM
    assert gemini.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert gemini.calls[0]["config"].title is None


async def test_retries_with_growing_waits() -> None:
    gemini = FakeGemini(api_error(429), api_error(503), httpx2.ConnectError("down"))
    embedder, waits = make_embedder(gemini)
    await embedder.embed_query("q")
    assert len(gemini.calls) == 4
    for wait, base in zip(waits, [2, 4, 8], strict=True):
        assert base <= wait <= base * 1.25


async def test_waits_as_long_as_google_asks() -> None:
    embedder, waits = make_embedder(FakeGemini(api_error(429, {"retryDelay": "34s"})))
    await embedder.embed_query("q")
    assert 34 <= waits[0] <= 34 * 1.25


async def test_gives_up_eventually() -> None:
    gemini = FakeGemini(*[api_error(503)] * 20)
    embedder, waits = make_embedder(gemini)
    with pytest.raises(EmbeddingError, match="busy"):
        await embedder.embed_query("q")
    assert len(gemini.calls) == MAX_ATTEMPTS
    assert len(waits) == MAX_ATTEMPTS - 1


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (DAILY_QUOTA, EmbeddingUnavailableError),
        (api_error(400), EmbeddingError),
        (embeddings(2), EmbeddingError),  # wrong count
        (embeddings(1, dim=10), EmbeddingError),  # wrong size
    ],
)
async def test_does_not_retry_hopeless_errors(step: Any, expected: type[Exception]) -> None:
    gemini = FakeGemini(step)
    embedder, _ = make_embedder(gemini)
    with pytest.raises(expected):
        await embedder.embed_query("q")
    assert len(gemini.calls) == 1


def test_batches_respect_tokens_and_text_count() -> None:
    embedder, _ = make_embedder(FakeGemini(), tpm=400, rpm=3)  # 100 tokens, 3 texts per batch
    assert list(embedder.batches([])) == []
    assert list(embedder.batches(["x" * 200] * 3)) == [slice(0, 2), slice(2, 3)]
    assert list(embedder.batches(["x"] * 7)) == [slice(0, 3), slice(3, 6), slice(6, 7)]
    assert list(embedder.batches(["x" * 800, "x"])) == [slice(0, 1), slice(1, 2)]
