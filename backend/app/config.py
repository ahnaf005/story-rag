from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_ignore_empty=True, extra="ignore")

    database_url: SecretStr
    gemini_api_key: SecretStr
    generation_model: str
    embedding_provider: Literal["gemini", "ollama"] = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = Field(default=768, gt=0)
    embed_tpm_limit: int = Field(default=30_000, gt=0)
    embed_rpm_limit: int = Field(default=90, gt=0)
    ollama_url: str = "http://localhost:11434"
    min_similarity: float = Field(default=0.45, ge=-1, le=1)
    max_upload_mb: int = Field(default=10, gt=0)
    frontend_origin: str = "http://localhost:3000"


@lru_cache
def get_settings() -> Settings:
    """Load settings, or exit naming the bad variables. Values are never shown."""
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        # str(exc) would include the rejected values, so report names and types only.
        problems = [
            f"  {str(e['loc'][0]).upper()}: {'missing' if e['type'] == 'missing' else 'invalid'}"
            for e in exc.errors(include_input=False)
        ]
    raise SystemExit(
        "Invalid configuration. Check backend/.env (see .env.example):\n" + "\n".join(problems)
    )
