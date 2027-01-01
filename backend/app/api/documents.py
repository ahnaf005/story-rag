import asyncio
from datetime import datetime
from pathlib import PureWindowsPath
from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from psycopg.rows import dict_row
from pydantic import BaseModel
from starlette.datastructures import UploadFile

from app.config import get_settings
from app.ingest.parse import ParseError, SourceType
from app.ingest.pipeline import (
    Collection,
    DuplicateDocumentError,
    create_document,
    ingest_document,
)
from app.ingest.validate import validate_upload

MULTIPART_OVERHEAD_BYTES = 10_000

router = APIRouter(prefix="/api/documents")


class DocumentInfo(BaseModel):
    id: UUID
    title: str
    collection: str
    source_type: str
    filename: str
    metadata: dict[str, Any]
    status: str
    error: str | None
    page_count: int | None
    char_count: int | None
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class ChunkInfo(BaseModel):
    chunk_index: int
    text: str
    page_start: int | None
    page_end: int | None
    char_start: int
    char_end: int
    has_embedding: bool


class DocumentDetail(DocumentInfo):
    chunks: list[ChunkInfo]


DOCUMENT_COLUMNS = ", ".join(DocumentInfo.model_fields)


@router.post("", status_code=202, response_model=None)
async def upload(request: Request, background: BackgroundTasks) -> dict[str, str] | JSONResponse:
    """Multipart form with one `file`. Processing continues after the response."""
    max_mb = get_settings().max_upload_mb
    max_bytes = max_mb * 1024 * 1024
    too_large = HTTPException(413, f"This file is larger than {max_mb} MB.")
    # Check the declared size first, so a huge body is never read.
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > max_bytes + MULTIPART_OVERHEAD_BYTES:
        raise too_large

    async with request.form(max_files=1, max_fields=5) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile) or not file.filename:
            raise HTTPException(400, "Send one file in the `file` field.")
        filename = _clean_filename(file.filename)
        data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise too_large
    try:
        source_type = await asyncio.to_thread(validate_upload, filename, data)
    except ParseError as exc:
        raise HTTPException(415, str(exc)) from exc

    try:
        document_id = await _create_or_replace_failed(request, data, source_type, filename)
    except DuplicateDocumentError as exc:
        return JSONResponse({"detail": str(exc), "id": str(exc.document_id)}, 409)
    background.add_task(_ingest, request.app, document_id, data, source_type)
    return {"id": str(document_id)}


@router.get("")
async def list_documents(
    request: Request, collection: Collection | None = None
) -> list[DocumentInfo]:
    async with (
        request.app.state.pool.connection() as conn,
        conn.cursor(row_factory=dict_row) as cur,
    ):
        await cur.execute(
            f"SELECT {DOCUMENT_COLUMNS} FROM documents "
            "WHERE %(collection)s::text IS NULL OR collection = %(collection)s "
            "ORDER BY created_at DESC, id",
            {"collection": collection},
        )
        return [DocumentInfo.model_validate(row) for row in await cur.fetchall()]


@router.get("/{document_id}")
async def get_document(request: Request, document_id: UUID) -> DocumentDetail:
    async with (
        request.app.state.pool.connection() as conn,
        conn.cursor(row_factory=dict_row) as cur,
    ):
        await cur.execute(f"SELECT {DOCUMENT_COLUMNS} FROM documents WHERE id = %s", (document_id,))
        document = await cur.fetchone()
        if document is None:
            raise HTTPException(404, "This document does not exist.")
        await cur.execute(
            "SELECT chunk_index, text, page_start, page_end, char_start, char_end, "
            "embedding IS NOT NULL AS has_embedding "
            "FROM chunks WHERE document_id = %s ORDER BY chunk_index",
            (document_id,),
        )
        return DocumentDetail(**document, chunks=await cur.fetchall())


@router.delete("/{document_id}", status_code=204)
async def delete_document(request: Request, document_id: UUID) -> None:
    async with request.app.state.pool.connection() as conn:
        cur = await conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        if cur.rowcount == 0:
            raise HTTPException(404, "This document does not exist.")


def _clean_filename(name: str) -> str:
    """Drop any folders (either slash style) and characters Postgres can't store."""
    return PureWindowsPath(name.replace("\x00", "")).name[-200:]


async def _create_or_replace_failed(
    request: Request, data: bytes, source_type: SourceType, filename: str
) -> UUID:
    """Uploading a file again after it failed is a retry, not a duplicate."""
    pool = request.app.state.pool

    async def create() -> UUID:
        return await create_document(
            pool,
            data,
            title=PureWindowsPath(filename).stem,
            collection="uploads",
            source_type=source_type,
            filename=filename,
        )

    try:
        return await create()
    except DuplicateDocumentError as exc:
        async with pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM documents "
                "WHERE id = %s AND status = 'failed' AND collection = 'uploads'",
                (exc.document_id,),
            )
        if cur.rowcount == 0:
            raise
    return await create()


async def _ingest(app: FastAPI, document_id: UUID, data: bytes, source_type: SourceType) -> None:
    async with app.state.ingest_slots:  # many uploads at once wait their turn
        await ingest_document(app.state.pool, app.state.embedder, document_id, data, source_type)
