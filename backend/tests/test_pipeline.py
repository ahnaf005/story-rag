"""Pipeline tests against the real database: uv run pytest -m db

Temporary copies of the tables hide the real ones, so real rows are never read or changed.
Everything also runs in one transaction that is always rolled back.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from fakes import DAILY_QUOTA, FakeGemini, api_error, make_embedder
from pgvector.psycopg import register_vector_async

from app import cli
from app.config import get_settings
from app.ingest.pipeline import DuplicateDocumentError, create_document, ingest_document, resume
from app.rag.retrieve import find_sections

pytestmark = [pytest.mark.anyio, pytest.mark.db]

LONG_TEXT = "\n\n".join(f"Paragraph {i}. " + "The clock kept ticking. " * 30 for i in range(12))


class RollbackPool:
    """Behaves like the pool, but every "commit" is only a savepoint."""

    def __init__(self, conn: psycopg.AsyncConnection) -> None:
        self.conn = conn

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[psycopg.AsyncConnection]:
        async with self.conn.transaction():
            yield self.conn


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    url = get_settings().database_url.get_secret_value()
    conn = await psycopg.AsyncConnection.connect(url, prepare_threshold=None)
    try:
        await register_vector_async(conn)
        await conn.execute(
            "CREATE TEMP TABLE documents (LIKE public.documents INCLUDING ALL);"
            "CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL)"
        )
        yield RollbackPool(conn)
    finally:
        await conn.rollback()
        await conn.close()


async def add(pool: Any, text: str, **fields: Any) -> tuple[UUID, bytes]:
    data = f"{text}\n\n{uuid4()}".encode()  # unique per call
    values: dict[str, Any] = {
        "title": "Test",
        "collection": "uploads",
        "source_type": "txt",
        "filename": "test.txt",
        **fields,
    }
    return await create_document(pool, data, **values), data


async def fetch(pool: Any, document_id: UUID) -> tuple[Any, ...]:
    """status, error, title, chunk_count, stored chunks, embedded chunks"""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT status, error, title, chunk_count, count(c.id), count(c.embedding) "
            "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
            "WHERE d.id = %s GROUP BY d.id",
            (document_id,),
        )
        row = await cur.fetchone()
    assert row is not None
    return tuple(row)


async def test_document_becomes_ready(pool: Any) -> None:
    document_id, data = await add(pool, f"### The Clock\n\n{LONG_TEXT}")
    embedder, _ = make_embedder(FakeGemini())
    assert await ingest_document(pool, embedder, document_id, data, "txt") is None

    status, error, title, chunk_count, stored, embedded = await fetch(pool, document_id)
    assert (status, error, title) == ("ready", None, "The Clock")
    assert chunk_count == stored == embedded > 1

    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT embedding_model, vector_norm(embedding) FROM chunks WHERE document_id = %s",
            (document_id,),
        )
        for model, norm in await cur.fetchall():
            assert model == "fake-model"
            assert norm == pytest.approx(1)


async def test_story_keeps_its_given_title(pool: Any) -> None:
    document_id, data = await add(pool, "### Inner\n\nText.", title="Given", collection="stories")
    embedder, _ = make_embedder(FakeGemini())
    await ingest_document(pool, embedder, document_id, data, "txt")
    assert (await fetch(pool, document_id))[2] == "Given"


async def test_search_filters_by_collection_model_and_status(pool: Any) -> None:
    embedder, _ = make_embedder(FakeGemini())
    ids = {}
    for collection in ("stories", "uploads"):
        document_id, data = await add(pool, "Text.", collection=collection)
        await ingest_document(pool, embedder, document_id, data, "txt")
        ids[collection] = document_id
    await add(pool, "Never embedded.")
    query = await embedder.embed_query("q")

    async def search(collection: Any, model: str = "fake-model") -> set[UUID]:
        found = await find_sections(pool, query, model, collection)
        assert all(section.similarity == pytest.approx(1) for section in found)
        return {section.document_id for section in found}

    assert await search("all") == set(ids.values())
    assert await search("stories") == {ids["stories"]}
    assert await search("uploads") == {ids["uploads"]}
    assert await search("all", model="other") == set()
    async with pool.connection() as conn:
        await conn.execute("UPDATE documents SET status = 'failed'")
    assert await search("all") == set()


async def test_same_file_twice(pool: Any) -> None:
    document_id, data = await add(pool, "Text.")
    with pytest.raises(DuplicateDocumentError) as exc:
        await create_document(
            pool, data, title="Copy", collection="uploads", source_type="txt", filename="b.txt"
        )
    assert exc.value.document_id == document_id


async def test_import_skips_finished_stories_and_redoes_empty_ones(
    pool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for sim in (1, 2):
        story = tmp_path / f"plot1/m/simulation{sim}/baseline.txt"
        story.parent.mkdir(parents=True)
        story.write_text(f"Story {sim}.")
    # Story 1 was interrupted before its chunks were saved.
    interrupted = await create_document(
        pool, b"Story 1.", title="T", collection="stories", source_type="txt", filename="1.txt"
    )

    @asynccontextmanager
    async def use_test_pool(settings: Any) -> AsyncIterator[Any]:
        yield pool

    gemini = FakeGemini()
    monkeypatch.setattr(cli, "create_pool", use_test_pool)
    monkeypatch.setattr(cli, "create_embedder", lambda settings: make_embedder(gemini)[0])

    assert await cli.run_import(tmp_path, None, None, dry_run=True) == 0
    assert gemini.calls == []
    assert await cli.run_import(tmp_path, None, None, dry_run=False) == 0
    assert len(gemini.calls) == 2
    assert (await fetch(pool, interrupted))[0] == "ready"

    capsys.readouterr()
    assert await cli.run_import(tmp_path, None, None, dry_run=False) == 0
    assert "2 stories found, 2 already imported" in capsys.readouterr().out
    assert len(gemini.calls) == 2


async def test_unreadable_file_is_marked_failed(pool: Any) -> None:
    document_id, _ = await add(pool, "x", source_type="pdf")
    embedder, _ = make_embedder(FakeGemini())
    assert await ingest_document(pool, embedder, document_id, b"not a pdf", "pdf") is not None
    status, error, *_, stored, embedded = await fetch(pool, document_id)
    assert (status, stored, embedded) == ("failed", 0, 0)
    assert "damaged" in error


async def test_resume_continues_after_a_partial_failure(pool: Any) -> None:
    document_id, data = await add(pool, LONG_TEXT)
    # One chunk per batch; the second one fails.
    gemini = FakeGemini(None, api_error(400))
    embedder, _ = make_embedder(gemini)
    embedder.batches = lambda texts: iter(  # type: ignore[method-assign]
        [slice(i, i + 1) for i in range(len(texts))]
    )
    assert await ingest_document(pool, embedder, document_id, data, "txt") is not None
    status, error, _, _, stored, embedded = await fetch(pool, document_id)
    assert (status, embedded) == ("failed", 1)
    assert "400" in error

    calls_before = len(gemini.calls)
    assert await resume(pool, embedder) == (1, 0)
    assert len(gemini.calls) - calls_before == stored - 1  # finished work isn't repeated
    status, error, _, chunk_count, _, embedded = await fetch(pool, document_id)
    assert (status, error) == ("ready", None)
    assert chunk_count == embedded == stored
    assert await resume(pool, embedder) == (0, 0)


async def test_resume_stops_when_the_daily_quota_is_gone(pool: Any) -> None:
    embedder, _ = make_embedder(FakeGemini(*[api_error(400)] * 2))
    for _ in range(2):
        document_id, data = await add(pool, "Text.")
        await ingest_document(pool, embedder, document_id, data, "txt")

    gemini = FakeGemini(DAILY_QUOTA)
    embedder, _ = make_embedder(gemini)
    assert await resume(pool, embedder) == (0, 1)
    assert len(gemini.calls) == 1
