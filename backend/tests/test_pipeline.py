"""Pipeline tests against the real database: uv run pytest -m db

Nothing is saved; see the `pool` fixture.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from fakes import DAILY_QUOTA, FakeGemini, api_error, make_embedder, make_settings

from app import cli
from app.api.chat import story_filters
from app.ingest.pipeline import DuplicateDocumentError, create_document, ingest_document, resume
from app.rag.retrieve import Scope, find_sections

pytestmark = [pytest.mark.anyio, pytest.mark.db]

LONG_TEXT = "\n\n".join(f"Paragraph {i}. " + "The clock kept ticking. " * 30 for i in range(12))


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


def use_pool(monkeypatch: pytest.MonkeyPatch, pool: Any) -> None:
    """Make the CLI use the test pool."""

    @asynccontextmanager
    async def use_test_pool(settings: Any) -> AsyncIterator[Any]:
        yield pool

    monkeypatch.setattr(cli, "create_pool", use_test_pool)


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
        found = await find_sections(pool, "Text?", query, model, Scope(collection=collection))
        assert all(section.similarity == pytest.approx(1) for section in found)
        return {section.document_id for section in found}

    assert await search("all") == set(ids.values())
    assert await search("stories") == {ids["stories"]}
    assert await search("uploads") == {ids["uploads"]}
    assert await search("all", model="other") == set()
    async with pool.connection() as conn:
        await conn.execute("UPDATE documents SET status = 'failed'")
    assert await search("all") == set()


async def test_search_filters_by_plot_and_model(pool: Any) -> None:
    embedder, _ = make_embedder(FakeGemini())
    ids: dict[Any, UUID] = {}
    for plot, model in ((1, "a"), (1, "b"), (12, "a")):
        document_id, data = await add(
            pool, "Text.", collection="stories", metadata={"plot": plot, "model": model}
        )
        await ingest_document(pool, embedder, document_id, data, "txt")
        ids[plot, model] = document_id
    upload_id, data = await add(pool, "Text.")
    await ingest_document(pool, embedder, upload_id, data, "txt")
    query = await embedder.embed_query("q")

    async def search(**scope: Any) -> set[UUID]:
        found = await find_sections(pool, "Text?", query, "fake-model", Scope(**scope))
        return {section.document_id for section in found}

    assert await search(plot=1) == {ids[1, "a"], ids[1, "b"]}
    assert await search(collection="stories", model="a") == {ids[1, "a"], ids[12, "a"]}
    assert await search(plot=12, model="a") == {ids[12, "a"]}
    assert await search(plot=12, model="b") == set()
    assert await search(collection="uploads", plot=1) == set()
    assert await search(document_id=upload_id) == {upload_id}
    assert await search(document_id=uuid4()) == set()

    request: Any = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(pool=pool)))
    filters = await story_filters(request)
    assert (filters.plots, filters.models) == ([1, 12], ["a", "b"])


async def test_search_prefers_rare_words(pool: Any) -> None:
    embedder, _ = make_embedder(FakeGemini())  # every text gets the same vector
    ids = []
    for text in ("The storm came.", "The greenhouse storm came.", "The storm came back."):
        document_id, data = await add(pool, text)
        await ingest_document(pool, embedder, document_id, data, "txt")
        ids.append(document_id)
    query = await embedder.embed_query("q")
    for question in (
        "Which storm hit the greenhouse?",
        "greenhouses",
        "it's a \\ 'greenhouse' & <b>!",
    ):
        found = await find_sections(pool, question, query, "fake-model", Scope())
        assert found[0].document_id == ids[1]
        assert len(found) == 3
    assert len(await find_sections(pool, "the of ???", query, "fake-model", Scope())) == 3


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
    use_pool(monkeypatch, pool)
    # Story 1 was interrupted before its chunks were saved.
    interrupted = await create_document(
        pool, b"Story 1.", title="T", collection="stories", source_type="txt", filename="1.txt"
    )

    gemini = FakeGemini()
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


async def test_reembed_moves_documents_to_the_current_model(
    pool: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    old, _ = make_embedder(FakeGemini())
    old.model = "old-model"
    ids = []
    for text in ("One.", "Two."):
        document_id, data = await add(pool, text)
        await ingest_document(pool, old, document_id, data, "txt")
        ids.append(document_id)

    async def models() -> list[str]:
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT embedding_model FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE d.status = 'ready' AND embedding IS NOT NULL ORDER BY embedding_model"
            )
            return [row[0] for row in await cur.fetchall()]

    gemini = FakeGemini(None, DAILY_QUOTA)
    monkeypatch.setattr(cli, "create_embedder", lambda settings: make_embedder(gemini)[0])
    use_pool(monkeypatch, pool)

    assert await cli.run_reembed("outdated", dry_run=True) == 0
    assert gemini.calls == []
    # The quota runs out after one document: the other keeps its old embedding and stays ready.
    assert await cli.run_reembed("outdated", dry_run=False) == 1
    assert await models() == ["fake-model", "old-model"]
    assert await cli.run_reembed("outdated", dry_run=False) == 0
    assert await models() == ["fake-model", "fake-model"]
    assert len(gemini.calls) == 3

    capsys.readouterr()
    assert await cli.run_reembed("outdated", dry_run=False) == 0
    assert "Nothing to do" in capsys.readouterr().out
    assert len(gemini.calls) == 3
    assert await cli.run_reembed("all", dry_run=False) == 0
    assert len(gemini.calls) == 5


async def test_reembed_refuses_another_dimension(
    pool: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_pool(monkeypatch, pool)
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(embedding_dim=1024))
    assert await cli.run_reembed("all", dry_run=False) == 1
    assert "needs a new migration" in capsys.readouterr().out


async def test_resume_stops_when_the_daily_quota_is_gone(pool: Any) -> None:
    embedder, _ = make_embedder(FakeGemini(*[api_error(400)] * 2))
    for _ in range(2):
        document_id, data = await add(pool, "Text.")
        await ingest_document(pool, embedder, document_id, data, "txt")

    gemini = FakeGemini(DAILY_QUOTA)
    embedder, _ = make_embedder(gemini)
    assert await resume(pool, embedder) == (0, 1)
    assert len(gemini.calls) == 1
