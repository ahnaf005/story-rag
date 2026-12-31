from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from app.config import Settings

Pool = AsyncConnectionPool[AsyncConnection]


async def _configure(conn: AsyncConnection) -> None:
    await register_vector_async(conn)
    await conn.commit()


def create_pool(settings: Settings) -> Pool:
    """Build a closed pool; the app opens it on startup. Needs the migrations applied."""
    return AsyncConnectionPool(
        settings.database_url.get_secret_value(),
        min_size=1,
        max_size=5,
        open=False,
        configure=_configure,
        # Neon suspends idle databases and drops connections, so test them before use.
        check=AsyncConnectionPool.check_connection,
        # Neon's pooler shares server connections, so avoid server-side prepared statements.
        kwargs={"prepare_threshold": None},
    )


async def vector_column_dim(pool: Pool) -> int | None:
    """Dimension of chunks.embedding, or None if the table is missing."""
    async with pool.connection(timeout=10) as conn:
        cur = await conn.execute(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
        )
        row = await cur.fetchone()
    return row[0] if row else None
