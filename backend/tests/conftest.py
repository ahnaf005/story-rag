from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import psycopg
import pytest
from fastapi.testclient import TestClient
from pgvector.psycopg import register_vector_async

from app import config, main
from app.config import get_settings


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The API with fake settings and no database."""
    for name, value in {
        "DATABASE_URL": "postgresql://u:hunter2@host/db",
        "GEMINI_API_KEY": "x",
        "GENERATION_MODEL": "x",
        "EMBEDDING_DIM": "768",
        "FRONTEND_ORIGIN": "http://localhost:3000",
        "MAX_UPLOAD_MB": "1",
    }.items():
        monkeypatch.setenv(name, value)
    config.get_settings.cache_clear()
    monkeypatch.setattr(main, "create_pool", lambda settings: AsyncMock())
    monkeypatch.setattr(main, "fail_interrupted_uploads", AsyncMock())
    with TestClient(main.create_app()) as test_client:
        yield test_client
    config.get_settings.cache_clear()


class RollbackPool:
    """Behaves like the pool, but every "commit" is only a savepoint."""

    def __init__(self, conn: psycopg.AsyncConnection) -> None:
        self.conn = conn

    @asynccontextmanager
    async def connection(
        self, timeout: float | None = None
    ) -> AsyncIterator[psycopg.AsyncConnection]:
        async with self.conn.transaction():
            yield self.conn


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    """The real database, for tests marked `db`.

    Temporary copies of the tables hide the real ones, so real rows are never read or changed.
    Everything also runs in one transaction that is always rolled back.
    """
    url = get_settings().database_url.get_secret_value()
    conn = await psycopg.AsyncConnection.connect(url, prepare_threshold=None)
    try:
        await register_vector_async(conn)
        await conn.execute(
            "CREATE TEMP TABLE documents (LIKE public.documents INCLUDING ALL);"
            "CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL);"
            "ALTER TABLE pg_temp.chunks ADD FOREIGN KEY (document_id) "
            "REFERENCES pg_temp.documents ON DELETE CASCADE"
        )
        yield RollbackPool(conn)
    finally:
        await conn.rollback()
        await conn.close()
