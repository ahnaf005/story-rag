from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from psycopg_pool import PoolTimeout

from app import config, main
from app.api import chat
from app.ingest.embed import EmbeddingUnavailableError
from app.rag.answer import AnswerError, ChatAnswer


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@host/db")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("GENERATION_MODEL", "x")
    config.get_settings.cache_clear()
    monkeypatch.setattr(main, "create_pool", lambda settings: AsyncMock())
    with TestClient(main.create_app()) as test_client:
        yield test_client
    config.get_settings.cache_clear()


@pytest.fixture
def answer(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock(return_value=ChatAnswer(answer="Yes.", sections=[], low_confidence=False))
    monkeypatch.setattr(chat, "answer_question", mock)
    return mock


def test_chat(client: TestClient, answer: AsyncMock) -> None:
    history = [{"role": "user", "content": str(n)} for n in range(10)]
    response = client.post(
        "/api/chat", json={"question": "  Who? ", "collection": "stories", "history": history}
    )
    assert response.status_code == 200
    assert response.json() == {"answer": "Yes.", "sections": [], "low_confidence": False}
    *_, question, collection, sent_history = answer.call_args.args
    assert (question, collection) == ("Who?", "stories")
    assert [turn.content for turn in sent_history] == ["4", "5", "6", "7", "8", "9"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "x", "collection": "secrets"},
        {"question": "x", "history": [{"role": "system", "content": "x"}]},
    ],
)
def test_bad_requests(client: TestClient, answer: AsyncMock, body: dict[str, Any]) -> None:
    assert client.post("/api/chat", json=body).status_code == 422
    answer.assert_not_called()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (EmbeddingUnavailableError("Ollama is not responding."), "Ollama"),
        (AnswerError("Gemini is busy."), "busy"),
        (PoolTimeout("u:hunter2@host"), "database"),
    ],
)
def test_outages(client: TestClient, answer: AsyncMock, error: Exception, message: str) -> None:
    answer.side_effect = error
    response = client.post("/api/chat", json={"question": "Who?"})
    assert response.status_code == 503
    assert message in response.json()["detail"]
    assert "hunter2" not in response.text
