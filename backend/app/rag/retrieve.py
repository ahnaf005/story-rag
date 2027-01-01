"""Find the sections most similar to a question."""

from typing import Any, Literal
from uuid import UUID

from pgvector import Vector
from psycopg.rows import dict_row
from pydantic import BaseModel

from app.db import Pool

CANDIDATES = 20
MAX_SECTIONS = 3

CollectionFilter = Literal["all", "stories", "uploads"]


class Candidate(BaseModel):
    document_id: UUID
    title: str
    collection: str
    source_type: str
    metadata: dict[str, Any]
    page_start: int | None
    page_end: int | None
    chunk_index: int
    char_start: int
    char_end: int
    similarity: float
    text: str


async def find_sections(
    pool: Pool, query: list[float], embedding_model: str, collection: CollectionFilter
) -> list[Candidate]:
    """The best few sections, most similar first."""
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        # The index is searched before the filters apply. Keep scanning until enough rows pass,
        # or a small collection could come back empty.
        await cur.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        await cur.execute(
            "SELECT c.document_id, d.title, d.collection, d.source_type, d.metadata, "
            "c.page_start, c.page_end, c.chunk_index, c.char_start, c.char_end, c.text, "
            "1 - (c.embedding <=> %(query)s) AS similarity "
            "FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE c.embedding_model = %(model)s AND d.status = 'ready' "
            "AND (%(collection)s = 'all' OR d.collection = %(collection)s) "
            "ORDER BY c.embedding <=> %(query)s LIMIT %(limit)s",
            {
                "query": Vector(query),
                "model": embedding_model,
                "collection": collection,
                "limit": CANDIDATES,
            },
        )
        rows = await cur.fetchall()
    return pick_sections([Candidate.model_validate(row) for row in rows])


def pick_sections(candidates: list[Candidate]) -> list[Candidate]:
    """Take the first few, skipping any that share text with one already taken."""
    picked: list[Candidate] = []
    for candidate in candidates:
        if len(picked) == MAX_SECTIONS:
            break
        if not any(_overlap(candidate, other) for other in picked):
            picked.append(candidate)
    return picked


def _overlap(a: Candidate, b: Candidate) -> bool:
    same_document = a.document_id == b.document_id
    return same_document and a.char_start < b.char_end and b.char_start < a.char_end
