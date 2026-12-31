"""Apply pending SQL migrations: uv run python -m app.migrate"""

import re
from pathlib import Path
from typing import Any

import psycopg

from app.config import get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


def find_migrations(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.sql"))
    numbers = []
    for file in files:
        match = re.match(r"(\d{3})_", file.name)
        if not match:
            raise SystemExit(f"Migration name must look like 001_name.sql: {file.name}")
        numbers.append(match[1])
    if len(set(numbers)) != len(numbers):
        raise SystemExit("Two migrations share the same number.")
    return files


def apply_migrations(conn: psycopg.Connection[Any], directory: Path) -> list[str]:
    """Apply pending files in order, all or nothing. Returns the names applied."""
    files = find_migrations(directory)
    applied = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(727001)")  # one migration run at a time
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(filename text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {row[0] for row in conn.execute("SELECT filename FROM schema_migrations")}
        for file in files:
            if file.name in done:
                continue
            conn.execute(file.read_bytes())
            conn.execute("INSERT INTO schema_migrations (filename) VALUES (%s)", (file.name,))
            applied.append(file.name)
    return applied


def main() -> None:
    url = get_settings().database_url.get_secret_value()
    with psycopg.connect(url, prepare_threshold=None) as conn:
        applied = apply_migrations(conn, MIGRATIONS_DIR)
    print("\n".join(f"Applied {name}" for name in applied) or "Nothing to apply.")


if __name__ == "__main__":
    main()
