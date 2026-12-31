"""Run with: uv run uvicorn app.main:create_app --factory --reload"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db import create_pool, vector_column_dim

logger = logging.getLogger(__name__)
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
    app.state.pool = create_pool(get_settings())
    await app.state.pool.open()
    try:
        yield
    finally:
        await app.state.pool.close()


def create_app() -> FastAPI:
    app = FastAPI(title="Story RAG", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[get_settings().frontend_origin],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)
    return app
