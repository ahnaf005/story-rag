"""Run with: uv run uvicorn app.main:create_app --factory --reload"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import chat, documents
from app.config import get_settings
from app.db import create_pool, vector_column_dim
from app.ingest.embed import create_embedder
from app.ingest.pipeline import fail_interrupted_uploads
from app.rag.answer import create_answerer

logger = logging.getLogger(__name__)
MAX_PARALLEL_UPLOADS = 2

router = APIRouter(prefix="/api")


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    settings = get_settings()
    error = None
    try:
        dim = await vector_column_dim(request.app.state.pool)
        if dim is None:
            error = "The chunks table is missing. Run the migrations."
        elif dim != settings.embedding_dim:
            error = f"EMBEDDING_DIM is {settings.embedding_dim} but the database uses {dim}."
    except psycopg.Error as exc:  # includes PoolTimeout
        logger.warning("Health check failed: %s", type(exc).__name__)
        error = "The database is unreachable, or pgvector is missing. Run the migrations."
    if error:
        return JSONResponse({"status": "error", "error": error}, status_code=503)
    return JSONResponse({"status": "ok"})


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.embedder = create_embedder(settings)
    app.state.answerer = create_answerer(settings)
    app.state.pool = create_pool(settings)
    app.state.ingest_slots = asyncio.Semaphore(MAX_PARALLEL_UPLOADS)
    await app.state.pool.open()
    try:
        try:
            await fail_interrupted_uploads(app.state.pool)
        except psycopg.Error as exc:  # start anyway; /api/health reports the problem
            logger.warning("Could not check for interrupted uploads: %s", type(exc).__name__)
        yield
    finally:
        await app.state.pool.close()


async def database_error(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Database error on %s: %s", request.url.path, type(exc).__name__)
    return JSONResponse({"detail": "The database is not available. Try again."}, 503)


def create_app() -> FastAPI:
    app = FastAPI(title="Story RAG", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[get_settings().frontend_origin],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.add_exception_handler(psycopg.Error, database_error)
    app.include_router(router)
    app.include_router(chat.router)
    app.include_router(documents.router)
    return app
