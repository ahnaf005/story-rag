# Story RAG

Ask questions about a collection of short stories and your own uploaded documents. The app finds
the 3 most relevant sections and Gemini writes an answer that cites them.

You can chat with the documents, see the sections behind every answer, and upload your own files.
To chat with a single document, open it on the Documents page and press "Ask about this document".
See [CLAUDE.md](CLAUDE.md) for the full spec.

## Requirements

- [uv](https://docs.astral.sh/uv/) (Python 3.12)
- Node 24 (`nvm use` reads `.nvmrc`)
- A [Neon](https://neon.tech) Postgres database
- A [Google AI Studio](https://aistudio.google.com) API key

## Setup

```bash
cd backend
cp .env.example .env          # fill in DATABASE_URL, GEMINI_API_KEY and GENERATION_MODEL
uv sync
uv run python -m app.migrate  # creates the tables

cd ../frontend
nvm use
cp .env.example .env.local
npm install
```

`GENERATION_MODEL=gemini-3.5-flash-lite` works well on the free tier.

## Run

```bash
# Terminal 1, from backend/
uv run uvicorn app.main:create_app --factory --reload

# Terminal 2, from frontend/
npm run dev
```

Open http://localhost:3000. The API's health check is at http://localhost:8000/api/health.

## Import the stories

From `backend/`:

```bash
uv run python -m app.cli import-stories <path-to>/output/openai --dry-run
uv run python -m app.cli import-stories <path-to>/output/openai --plots 1
```

Leave out `--plots` to import everything. Stories that were already imported are skipped.

To embed locally without a quota, install [Ollama](https://ollama.com), run
`ollama pull qwen3-embedding:4b`, and set `EMBEDDING_PROVIDER=ollama` and
`EMBEDDING_MODEL=qwen3-embedding:4b` (or the lighter `embeddinggemma`). Choose before importing: vectors from different models
can't be mixed.

If embedding is interrupted or hits the Gemini quota, finish it with (from `backend/`):

```bash
uv run python -m app.cli resume
```

## Ask a question

From `backend/`, with Ollama running if you embed locally:

```bash
uv run python -m app.cli ask "Who loved the burned chair outside the bakery?"
uv run python -m app.cli ask "How does it end?" --plot 2 --model gpt-5.5
```

## Upload a document

Use the Documents page, or the API:

```bash
curl -F file=@notes.pdf http://localhost:8000/api/documents
curl http://localhost:8000/api/documents?collection=uploads   # shows its status
```

`.txt`, `.docx` and text-based `.pdf` files up to 10 MB work. `.doc` also needs LibreOffice.

## Checks

```bash
# backend/
uv run ruff check . && uv run mypy app && uv run pytest
uv run pytest -m db   # pipeline tests on the real database; nothing is saved

# frontend/
npm run lint && npx tsc --noEmit
```
