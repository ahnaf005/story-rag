from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from app.migrate import apply_migrations, find_migrations


class FakeConn:
    """Records executed SQL and remembers applied migrations."""

    def __init__(self) -> None:
        self.applied: list[str] = []
        self.ran: list[bytes] = []

    def transaction(self) -> Any:
        return nullcontext()

    def execute(self, sql: str | bytes, params: tuple[str, ...] = ()) -> list[tuple[str]]:
        if isinstance(sql, bytes):
            self.ran.append(sql)
        elif sql.startswith("INSERT"):
            self.applied.append(params[0])
        return [(name,) for name in self.applied]


def test_applies_in_order_and_only_once(tmp_path: Path) -> None:
    (tmp_path / "002_b.sql").write_text("B")
    (tmp_path / "001_a.sql").write_text("A")
    conn: Any = FakeConn()
    assert apply_migrations(conn, tmp_path) == ["001_a.sql", "002_b.sql"]
    assert conn.ran == [b"A", b"B"]
    assert apply_migrations(conn, tmp_path) == []

    (tmp_path / "003_c.sql").write_text("C")
    assert apply_migrations(conn, tmp_path) == ["003_c.sql"]


@pytest.mark.parametrize("names", [["init.sql"], ["001_a.sql", "001_b.sql"]])
def test_rejects_bad_names(tmp_path: Path, names: list[str]) -> None:
    for name in names:
        (tmp_path / name).touch()
    with pytest.raises(SystemExit):
        find_migrations(tmp_path)
