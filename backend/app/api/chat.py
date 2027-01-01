from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from app.config import get_settings
from app.ingest.embed import EmbeddingError
from app.rag.answer import AnswerError, ChatAnswer, Turn, answer_question
from app.rag.retrieve import CollectionFilter

MAX_HISTORY_TURNS = 6

router = APIRouter(prefix="/api")


class ChatRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    collection: CollectionFilter = "all"
    history: list[Turn] = Field(default=[], max_length=50)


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
            body.collection,
            body.history[-MAX_HISTORY_TURNS:],
        )
    except (EmbeddingError, AnswerError) as exc:
        raise HTTPException(503, str(exc)) from exc
