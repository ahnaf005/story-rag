"""Documents API. Tests marked `db` use the real database, and nothing is saved."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from fakes import FakeGemini, api_error, make_embedder
from fastapi.testclient import TestClient

from app import main
from app.ingest.pipeline import create_document, fail_interrupted_uploads


@pytest.mark.parametrize(
    ("files", "status", "message"),
    [
        ({"file": ("a.exe", b"x")}, 415, "Only .txt"),
        ({"file": ("a.pdf", b"not a pdf")}, 415, "not a valid .pdf"),
        ({"file": ("a.txt", b"x" * (1024 * 1024 + 1))}, 413, "larger than 1 MB"),
        ({"file": ("a.txt", b"x" * (3 * 1024 * 1024))}, 413, "larger than 1 MB"),
        ({"other": ("a.txt", b"x")}, 400, "one file"),
    ],
)
def test_bad_uploads(client: TestClient, files: Any, status: int, message: str) -> None:
    response = client.post("/api/documents", files=files)
    assert response.status_code == status
    assert message in response.json()["detail"]


def test_bad_parameters(client: TestClient) -> None:
    assert client.get("/api/documents/not-a-uuid").status_code == 422
    assert client.get("/api/documents?collection=secrets").status_code == 422


@pytest.fixture
async def api(pool: Any) -> AsyncIterator[httpx2.AsyncClient]:
    app = main.create_app()
    app.state.pool = pool
    app.state.embedder = make_embedder(FakeGemini())[0]
    app.state.ingest_slots = asyncio.Semaphore(1)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        client.app = app  # type: ignore[attr-defined]
        yield client


async def send(api: httpx2.AsyncClient, data: bytes, name: str = "notes.txt") -> httpx2.Response:
    return await api.post("/api/documents", files={"file": (name, data)})


@pytest.mark.anyio
@pytest.mark.db
async def test_upload_list_detail_delete(api: httpx2.AsyncClient) -> None:
    response = await send(api, b"Hello there.", "C:\\docs\\My notes.txt")
    assert response.status_code == 202
    document_id = response.json()["id"]

    [listed] = (await api.get("/api/documents?collection=uploads")).json()
    assert (await api.get("/api/documents")).json() == [listed]
    assert (await api.get("/api/documents?collection=stories")).json() == []
    assert listed["id"] == document_id
    assert listed["filename"] == "My notes.txt"
    assert listed["title"] == "My notes"
    assert (listed["status"], listed["chunk_count"]) == ("ready", 1)

    detail = (await api.get(f"/api/documents/{document_id}")).json()
    assert detail["chunks"] == [
        {
            "chunk_index": 0,
            "text": "Hello there.",
            "page_start": None,
            "page_end": None,
            "char_start": 0,
            "char_end": 12,
            "has_embedding": True,
        }
    ]

    assert (await api.delete(f"/api/documents/{document_id}")).status_code == 204
    assert (await api.delete(f"/api/documents/{document_id}")).status_code == 404
    assert (await api.get(f"/api/documents/{document_id}")).status_code == 404
    assert (await api.get("/api/documents")).json() == []


@pytest.mark.anyio
@pytest.mark.db
async def test_duplicates_are_refused_but_failures_can_be_retried(
    api: httpx2.AsyncClient,
) -> None:
    app = api.app  # type: ignore[attr-defined]
    app.state.embedder = make_embedder(FakeGemini(api_error(400)))[0]
    failed_id = (await send(api, b"Same text.")).json()["id"]
    failed = (await api.get(f"/api/documents/{failed_id}")).json()
    assert failed["status"] == "failed"
    assert "400" in failed["error"]

    retry = await send(api, b"Same text.")
    assert retry.status_code == 202
    duplicate = await send(api, b"Same text.", "other.txt")
    assert duplicate.status_code == 409
    assert duplicate.json()["id"] == retry.json()["id"]
    assert "already" in duplicate.json()["detail"]
    [only] = (await api.get("/api/documents")).json()
    assert only["status"] == "ready"


@pytest.mark.anyio
@pytest.mark.db
async def test_interrupted_uploads_are_marked_failed(api: httpx2.AsyncClient, pool: Any) -> None:
    for collection in ("uploads", "stories"):
        fields: Any = {"title": "T", "collection": collection, "source_type": "txt"}
        await create_document(pool, uuid4().bytes, filename="a.txt", **fields)
    await fail_interrupted_uploads(pool)
    found = {d["collection"]: d for d in (await api.get("/api/documents")).json()}
    assert found["uploads"]["status"] == "failed"
    assert "again" in found["uploads"]["error"]
    assert found["stories"]["status"] == "pending"
