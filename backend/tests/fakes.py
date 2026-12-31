"""A stand-in for the Gemini client."""

from types import SimpleNamespace
from typing import Any

from google.genai import errors, types
from pydantic import SecretStr

from app.config import Settings
from app.ingest.embed import Embedder
from app.ingest.ratelimit import RateLimiter

DIM = 768


def api_error(code: int, *details: dict[str, Any]) -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "details": list(details)}})


DAILY_QUOTA = api_error(
    429, {"violations": [{"quotaId": "EmbedContentRequestsPerDayPerProjectPerModel-FreeTier"}]}
)


class FakeGemini:
    """Plays back `script` (exceptions or responses), then answers normally."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=self)

    async def embed_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        step = self.script.pop(0) if self.script else None
        if isinstance(step, Exception):
            raise step
        return step or embeddings(len(kwargs["contents"]))


def embeddings(count: int, dim: int = DIM) -> types.EmbedContentResponse:
    return types.EmbedContentResponse(
        embeddings=[types.ContentEmbedding(values=[3.0, 4.0] + [0.0] * (dim - 2))] * count
    )


def make_embedder(
    gemini: FakeGemini, tpm: int = 1_000_000, rpm: int = 1_000
) -> tuple[Embedder, list[float]]:
    """An embedder that records its waits instead of sleeping."""
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    settings = Settings(
        _env_file=None,
        database_url=SecretStr("x"),
        gemini_api_key=SecretStr("x"),
        generation_model="x",
        embedding_model="fake-model",
        embedding_dim=DIM,
    )
    client: Any = gemini
    return Embedder(client, settings, RateLimiter(tpm, rpm), sleep=sleep), waits
