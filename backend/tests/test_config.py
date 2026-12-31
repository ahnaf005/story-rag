from collections.abc import Iterator

import pytest

from app import config

NAMES = [name.upper() for name in config.Settings.model_fields]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DATABASE_URL", "GEMINI_API_KEY", "GENERATION_MODEL"):
        monkeypatch.setenv(name, "x")
    settings = config.get_settings()
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.embedding_dim == 768


def test_names_missing_and_empty_variables_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@host/db")
    monkeypatch.setenv("GENERATION_MODEL", "")
    with pytest.raises(SystemExit) as exc:
        config.get_settings()
    message = str(exc.value)
    assert "GEMINI_API_KEY: missing" in message
    assert "GENERATION_MODEL: missing" in message
    assert "DATABASE_URL" not in message


def test_values_are_never_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@host/db")
    monkeypatch.setenv("GEMINI_API_KEY", "key-abc")
    monkeypatch.setenv("GENERATION_MODEL", "x")
    assert "hunter2" not in repr(config.get_settings())
    assert "key-abc" not in repr(config.get_settings())

    config.get_settings.cache_clear()
    monkeypatch.setenv("EMBEDDING_DIM", "oops-secret")
    with pytest.raises(SystemExit) as exc:
        config.get_settings()
    assert "EMBEDDING_DIM: invalid" in str(exc.value)
    assert "oops-secret" not in str(exc.value)
