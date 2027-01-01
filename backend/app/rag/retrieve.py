"""Find the sections that best match a question, by meaning and by words."""

from typing import Any, Literal
from uuid import UUID

from pgvector import Vector
from psycopg.rows import dict_row
from pydantic import BaseModel

from app.db import Pool

POOL_SIZE = 50  # taken from each ranking before merging
CANDIDATES = 20
MAX_SECTIONS = 3

CollectionFilter = Literal["all", "stories", "uploads"]


class Scope(BaseModel):
    """Which documents to search. Only stories have a plot and a model."""

    collection: CollectionFilter = "all"
    plot: int | None = None
    model: str | None = None
    document_id: UUID | None = None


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


# Ranks chunks by meaning and by words, then merges the two rankings (reciprocal rank fusion).
# Words found in few chunks count more, so "greenhouse" beats "repaired".
SEARCH = """
WITH eligible AS NOT MATERIALIZED (
  SELECT c.id, c.words, c.embedding
  FROM chunks c JOIN documents d ON d.id = c.document_id
  WHERE c.embedding_model = %(model)s AND d.status = 'ready'
    AND (%(collection)s = 'all' OR d.collection = %(collection)s)
    AND (%(document_id)s::uuid IS NULL OR d.id = %(document_id)s)
    AND (%(plot)s::int IS NULL OR d.metadata->>'plot' = %(plot)s::text)
    AND (%(story_model)s::text IS NULL OR d.metadata->>'model' = %(story_model)s)
),
nearest AS (
  SELECT id, embedding <=> %(query)s AS distance
  FROM eligible ORDER BY distance LIMIT %(pool_size)s
),
hits AS (
  SELECT e.id, q.word
  FROM unnest(tsvector_to_array(to_tsvector('english', %(question)s))) AS q(word)
  JOIN eligible e ON e.words @@
    ('''' || replace(replace(q.word, '\\', '\\\\'), '''', '''''') || '''')::tsquery
),
weights AS (
  SELECT word, ln((SELECT count(*) FROM eligible)::float / count(*)) AS weight
  FROM hits GROUP BY word
),
matching AS (
  SELECT id, sum(weight) AS score
  FROM hits JOIN weights USING (word)
  GROUP BY id HAVING sum(weight) > 0 ORDER BY score DESC, id LIMIT %(pool_size)s
),
ranked AS (
  SELECT id, row_number() OVER (ORDER BY distance, id) AS place FROM nearest
  UNION ALL
  SELECT id, row_number() OVER (ORDER BY score DESC, id) FROM matching
),
best AS (
  SELECT id, sum(1.0 / (60 + place)) AS score
  FROM ranked GROUP BY id ORDER BY score DESC, id LIMIT %(limit)s
)
SELECT c.document_id, d.title, d.collection, d.source_type, d.metadata,
  c.page_start, c.page_end, c.chunk_index, c.char_start, c.char_end, c.text,
  1 - (c.embedding <=> %(query)s) AS similarity
FROM best JOIN chunks c USING (id) JOIN documents d ON d.id = c.document_id
ORDER BY best.score DESC, c.id
"""


async def find_sections(
    pool: Pool,
    question: str,
    query: list[float],
    embedding_model: str,
    scope: Scope,
) -> list[Candidate]:
    """The best few sections for a question and its embedding, best first."""
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        # The vector index is searched before the filters apply. Keep scanning until enough rows
        # pass, or a small collection could come back empty.
        await cur.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        await cur.execute(
            SEARCH,
            {
                "question": question,
                "query": Vector(query),
                "model": embedding_model,
                "collection": scope.collection,
                "document_id": scope.document_id,
                "plot": scope.plot,
                "story_model": scope.model,
                "pool_size": POOL_SIZE,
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
