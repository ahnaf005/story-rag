from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from app.config import get_settings
from app.ingest.embed import EmbeddingError
from app.rag.answer import AnswerError, ChatAnswer, Turn, answer_question
from app.rag.retrieve import Scope

MAX_HISTORY_TURNS = 6

router = APIRouter(prefix="/api")


class ChatRequest(Scope):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    history: list[Turn] = Field(default=[], max_length=50)


class StoryFilters(BaseModel):
    plots: list[int]
    models: list[str]


@router.get("/story-filters")
async def story_filters(request: Request) -> StoryFilters:
    """The plots and models that stories can be filtered by."""
    async with request.app.state.pool.connection() as conn:
        cur = await conn.execute(
            "SELECT DISTINCT (metadata->>'plot')::int, metadata->>'model' FROM documents "
            "WHERE collection = 'stories' AND metadata ? 'plot' AND metadata ? 'model'"
        )
        rows = await cur.fetchall()
    return StoryFilters(
        plots=sorted({row[0] for row in rows}), models=sorted({row[1] for row in rows})
    )


@router.post("/chat")
async def chat(body: ChatRequest, request: Request) -> ChatAnswer:
    state = request.app.state
    try:
        return await answer_question(
            state.pool,
            state.embedder,
            state.answerer,
            get_settings().min_similarity,
            body.question,
            Scope.model_validate(body.model_dump(include=set(Scope.model_fields))),
            body.history[-MAX_HISTORY_TURNS:],
        )
    except (EmbeddingError, AnswerError) as exc:
        raise HTTPException(503, str(exc)) from exc
