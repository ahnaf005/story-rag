from collections.abc import Iterator
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from psycopg_pool import PoolTimeout

from app import config, main


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@host/db")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("GENERATION_MODEL", "x")
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    monkeypatch.setenv("FRONTEND_ORIGIN", "http://localhost:3000")
    config.get_settings.cache_clear()
    monkeypatch.setattr(main, "create_pool", lambda settings: AsyncMock())
    with TestClient(main.create_app()) as test_client:
        yield test_client
    config.get_settings.cache_clear()


def set_dim(monkeypatch: pytest.MonkeyPatch, **mock_args: object) -> None:
    monkeypatch.setattr(main, "vector_column_dim", AsyncMock(**mock_args))


def test_ok(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    set_dim(monkeypatch, return_value=768)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("dim", [None, 1536])
def test_wrong_schema(client: TestClient, monkeypatch: pytest.MonkeyPatch, dim: int | None) -> None:
    set_dim(monkeypatch, return_value=dim)
    assert client.get("/api/health").status_code == 503


def test_database_down_hides_details(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    set_dim(monkeypatch, side_effect=PoolTimeout("host u:hunter2 failed"))
    response = client.get("/api/health")
    assert response.status_code == 503
    assert "hunter2" not in response.text


def test_cors_allows_only_the_frontend(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    set_dim(monkeypatch, return_value=768)
    for origin, allowed in [("http://localhost:3000", True), ("http://evil.test", False)]:
        headers = client.get("/api/health", headers={"Origin": origin}).headers
        assert ("access-control-allow-origin" in headers) is allowed
