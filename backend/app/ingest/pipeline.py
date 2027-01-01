"""Parse, chunk, embed and store documents.

Chunks are saved before they are embedded, so an interrupted document can be resumed.
"""

import asyncio
import hashlib
import logging
from collections.abc import Awaitable
from typing import Any, Literal, NamedTuple
from uuid import UUID

from pgvector import Vector
from psycopg.types.json import Jsonb

from app.db import Pool
from app.ingest.chunk import Chunk, chunk_blocks, full_text
from app.ingest.embed import Embedder, EmbeddingError, EmbeddingUnavailableError
from app.ingest.parse import ParsedDocument, ParseError, SourceType, parse

logger = logging.getLogger(__name__)

Collection = Literal["stories", "uploads"]
# Which existing embeddings to replace: none, those from another model, or all.
Replace = Literal["none", "outdated", "all"]

NEEDS_EMBEDDING = """(c.embedding IS NULL OR %(replace)s = 'all'
  OR (%(replace)s = 'outdated' AND c.embedding_model <> %(model)s))"""


class DuplicateDocumentError(Exception):
    def __init__(self, document_id: UUID) -> None:
        super().__init__("This file has already been added.")
        self.document_id = document_id


async def create_document(
    pool: Pool,
    data: bytes,
    *,
    title: str,
    collection: Collection,
    source_type: SourceType,
    filename: str,
    metadata: dict[str, Any] | None = None,
) -> UUID:
    """Add a `pending` document. Raises DuplicateDocumentError if the same file exists."""
    sha256 = hashlib.sha256(data).hexdigest()
    async with pool.connection() as conn:
        cur = await conn.execute(
            "INSERT INTO documents (title, collection, source_type, filename, sha256, metadata) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (sha256) DO NOTHING RETURNING id",
            (title, collection, source_type, filename, sha256, Jsonb(metadata or {})),
        )
        if row := await cur.fetchone():
            return UUID(str(row[0]))
        cur = await conn.execute("SELECT id FROM documents WHERE sha256 = %s", (sha256,))
        row = await cur.fetchone()
    if row is None:
        raise RuntimeError("The matching document was deleted at the same moment.")
    raise DuplicateDocumentError(UUID(str(row[0])))


async def ingest_document(
    pool: Pool, embedder: Embedder, document_id: UUID, data: bytes, source_type: SourceType
) -> Exception | None:
    """Run the whole pipeline. A failure is recorded on the document and returned."""

    async def work() -> None:
        await _set_processing(pool, document_id)
        # Parsing can be slow, so keep it off the event loop.
        parsed, chunks = await asyncio.to_thread(_parse_and_chunk, data, source_type)
        await _store_chunks(pool, document_id, parsed, chunks)
        await _embed_chunks(pool, embedder, document_id)

    return await _record_failure(pool, document_id, work())


async def resume(pool: Pool, embedder: Embedder) -> tuple[int, int]:
    """Embed every chunk that has no embedding yet. Returns (documents done, failed)."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT id FROM documents d WHERE EXISTS "
            "(SELECT 1 FROM chunks WHERE document_id = d.id AND embedding IS NULL) "
            "ORDER BY created_at, id"
        )
        ids = [row[0] for row in await cur.fetchall()]

    done = failed = 0
    for document_id in ids:

        async def work(document_id: UUID = document_id) -> None:
            await _set_processing(pool, document_id)
            await _embed_chunks(pool, embedder, document_id)

        error = await _record_failure(pool, document_id, work())
        done, failed = done + (error is None), failed + (error is not None)
        if isinstance(error, EmbeddingUnavailableError):
            break
    return done, failed


class ToEmbed(NamedTuple):
    id: UUID
    title: str
    chunks: int
    tokens: int


async def find_outdated(pool: Pool, model: str, replace: Replace) -> list[ToEmbed]:
    """Documents with chunks that `reembed_document` would embed."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT d.id, d.title, count(*), sum(c.token_estimate) "
            "FROM documents d JOIN chunks c ON c.document_id = d.id "
            f"WHERE {NEEDS_EMBEDDING} GROUP BY d.id ORDER BY d.created_at, d.id",
            {"model": model, "replace": replace},
        )
        return [ToEmbed(*row) for row in await cur.fetchall()]


async def reembed_document(
    pool: Pool, embedder: Embedder, document_id: UUID, replace: Replace
) -> EmbeddingError | None:
    """Replace a document's embeddings in place. A failure is returned.

    The status is left alone on failure: the old embeddings still work with the old model.
    """
    try:
        await _embed_chunks(pool, embedder, document_id, replace)
    except EmbeddingError as exc:
        return exc
    return None


async def fail_interrupted_uploads(pool: Pool) -> None:
    """At startup: uploads still in progress were cut off, because their file was only in memory."""
    async with pool.connection(timeout=10) as conn:
        await conn.execute(
            "UPDATE documents SET status = 'failed', updated_at = now(), "
            "error = 'Processing was interrupted. Upload the file again.' "
            "WHERE collection = 'uploads' AND status IN ('pending', 'processing')"
        )


def _parse_and_chunk(data: bytes, source_type: SourceType) -> tuple[ParsedDocument, list[Chunk]]:
    parsed = parse(data, source_type)
    return parsed, chunk_blocks(parsed.blocks)


async def _record_failure(pool: Pool, document_id: UUID, work: Awaitable[None]) -> Exception | None:
    try:
        await work
        return None
    except (ParseError, EmbeddingError) as exc:
        error: Exception = exc
        message = str(exc)
    except Exception as exc:
        logger.exception("Document %s failed", document_id)
        error = exc
        message = "Something went wrong while processing this document."
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE documents SET status = 'failed', error = %s, updated_at = now() WHERE id = %s",
            (message, document_id),
        )
    return error


async def _set_processing(pool: Pool, document_id: UUID) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE documents SET status = 'processing', error = NULL, updated_at = now() "
            "WHERE id = %s",
            (document_id,),
        )


async def _store_chunks(
    pool: Pool, document_id: UUID, parsed: ParsedDocument, chunks: list[Chunk]
) -> None:
    async with pool.connection() as conn, conn.cursor() as cur:
        # Stories are created with their final title; uploads may have one in the file.
        await cur.execute(
            "UPDATE documents SET page_count = %s, char_count = %s, updated_at = now(), "
            "title = CASE WHEN collection = 'uploads' THEN coalesce(%s, title) ELSE title END "
            "WHERE id = %s",
            (parsed.page_count, len(full_text(parsed.blocks)), parsed.title, document_id),
        )
        await cur.executemany(
            "INSERT INTO chunks (document_id, chunk_index, text, page_start, page_end, "
            "char_start, char_end, token_estimate) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    document_id,
                    index,
                    chunk.text,
                    chunk.page_start,
                    chunk.page_end,
                    chunk.char_start,
                    chunk.char_end,
                    chunk.token_estimate,
                )
                for index, chunk in enumerate(chunks)
            ],
        )


async def _embed_chunks(
    pool: Pool, embedder: Embedder, document_id: UUID, replace: Replace = "none"
) -> None:
    """Embed the chunks that need it, batch by batch, then mark the document ready."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT c.id, c.text, d.title FROM chunks c JOIN documents d ON d.id = c.document_id "
            f"WHERE d.id = %(id)s AND {NEEDS_EMBEDDING} ORDER BY c.chunk_index",
            {"id": document_id, "model": embedder.model, "replace": replace},
        )
        rows = await cur.fetchall()

    texts = [row[1] for row in rows]
    for batch in embedder.batches(texts):
        # No connection is held here: the rate limiter may wait up to a minute.
        vectors = await embedder.embed_documents(texts[batch], title=rows[0][2])
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(
                "UPDATE chunks SET embedding = %s, embedding_model = %s WHERE id = %s",
                [
                    (Vector(vector), embedder.model, row[0])
                    for vector, row in zip(vectors, rows[batch], strict=True)
                ],
            )

    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE documents SET status = 'ready', error = NULL, updated_at = now(), "
            "chunk_count = (SELECT count(*) FROM chunks WHERE document_id = documents.id) "
            "WHERE id = %s",
            (document_id,),
        )
