# Story RAG

Ask questions about a collection of documents and get short answers that cite their sources. The app
finds the 3 most relevant sections, Gemini writes an answer from them, and the page shows both, so
you can check every claim.

The collection starts with 240 AI-written short stories from
[creative-story-generation-with-llm](https://github.com/ahnaf005/creative-story-generation-with-llm),
and you can add your own documents.

[Features](#features) · [Architecture](#architecture) · [How it works](#how-it-works) ·
[Design choices](#design-choices) · [Model choices](#model-choices) · [Setup](#setup) ·
[Using it](#using-it) · [Limitations](#limitations)

## Features

**Chat**
- Answers cite their sections as `[1]`, `[2]`, `[3]`. Click a number to jump to the section.
- Each section shows its document, its location (section or page numbers) and how similar it is to
  the question.
- Follow-up questions work: "Why did she tell her that?" is understood from the conversation.
- Search everything, only the stories or only your uploads. Stories can also be narrowed to one plot
  or one model.
- "Ask about this document" limits the chat to a single document.
- When nothing relevant is found, the app says so instead of guessing.

**Documents**
- Upload `.txt`, `.docx` and text-based `.pdf` files by drag and drop, up to 10 MB each. `.doc` works
  if LibreOffice is installed.
- Files are processed in the background, with a live status and a readable message if one fails.
- Files are checked by content, not just by extension, and the same file can't be added twice.
- Browse all documents, read the sections each one was split into, and delete documents.

**Behind the scenes**
- Hybrid search: by meaning and by exact words.
- Embeddings from a local model (Ollama) or from the Gemini API, chosen in the settings.
- Interrupted imports continue where they stopped, and switching the embedding model takes one command.
- Importing stories, asking questions and maintenance also work from the command line.

## Architecture

```mermaid
flowchart LR
  user([Browser]) --> web["Web app<br/>Next.js + MUI"]
  web -->|REST| api["API<br/>FastAPI"]
  cli["Command line"] --> core
  api --> core

  subgraph core [Python backend]
    ingest["Ingestion<br/>parse, chunk, embed, store"]
    rag["Question answering<br/>search, pick 3, answer"]
  end

  ingest --> embed["Embedding model<br/>Ollama or Gemini"]
  rag --> embed
  rag --> gemini["Gemini<br/>writes the answer"]
  ingest --> db[("Neon Postgres<br/>pgvector + word index")]
  rag --> db
```

| Part | Built with | Job |
|---|---|---|
| `frontend/` | Next.js, TypeScript, MUI | The Chat and Documents pages. Only talks to the API, and never holds a key. |
| `backend/app/api/` | FastAPI | Uploads, document list, chat. |
| `backend/app/ingest/` | PyMuPDF, python-docx | Turns files into embedded chunks. |
| `backend/app/rag/` | SQL, google-genai | Finds sections and writes answers. |
| `backend/migrations/` | Plain SQL | The database structure. |
| Database | Neon Postgres, pgvector | Two main tables: `documents`, and `chunks` with their text, vector and words. |

## How it works

### Adding a document

1. **Parse.** The text is extracted, with page numbers for PDFs. Scanned PDFs are refused because they
   contain no text.
2. **Chunk.** Paragraphs are packed into chunks of about 600 tokens, and each chunk repeats about 100
   tokens of the one before it, so an idea that crosses a border isn't lost. Headings in Word
   files start a new chunk, and paragraphs are only split when they are too long on their own.
3. **Store.** Chunks are saved before they are embedded, which is why an interrupted job can continue.
4. **Embed.** Each chunk becomes a list of 768 numbers that represents its meaning. When every chunk
   has one, the document is ready to search.

### Answering a question

1. **Rewrite.** If there is earlier conversation, Gemini first turns the question into one that makes
   sense on its own ("Why did Miss Emily tell Lara about her past?").
2. **Search twice.** The question is embedded, and Postgres finds the 50 chunks closest in meaning and
   the 50 that best match its words. Rare words count more than common ones.
3. **Merge.** The two lists are combined by position (reciprocal rank fusion), so chunks that do well
   in both come first.
4. **Pick 3.** The best 3 chunks are kept, skipping any that overlap one already picked.
5. **Check relevance.** If even the best match is too weak, the app says it found nothing relevant
   and doesn't call Gemini to write an answer. This check is skipped when you chat with one document,
   so that broad questions like "What is this about?" work.
6. **Answer.** Gemini gets the 3 sections and must answer only from them, with citations. Citation
   numbers that don't match a section are removed.

## Design choices

| Choice | Why |
|---|---|
| **One Postgres database for everything** | Documents, vectors and word search stay together, so filters and ranking are one SQL query and there is no second system to keep in sync. |
| **Hybrid search** | Search by meaning alone missed an uploaded PDF that was the only document mentioning a greenhouse. Adding word search fixed that, and raised the share of test questions with the right text in the 3 sections from 75% to 85%. |
| **3 sections per answer** | Few enough to read and check yourself. The cost is that broad summaries are incomplete. |
| **Chunks of about 600 tokens, with overlap** | Long enough to hold a scene, short enough to be about one thing. |
| **Saying "nothing found"** | A similarity cutoff stops off-topic questions before an answer is written. In testing, answerable questions scored at least 0.48 and off-topic ones at most 0.44, so the cutoff is 0.45. |
| **Documents are treated as data** | Sections are wrapped in tags their text can't close, and Gemini is told never to follow instructions inside them. This lowers the risk from a malicious upload, but can't remove it. |
| **Original files aren't kept** | Only the text is stored, which saves space on Neon's free plan. |
| **Re-embedding in place** | Every vector records its model, and a search only compares vectors from the current one. Switching models can be interrupted without losing anything. |
| **Plain SQL, no ORM or RAG framework** | The search is the heart of the app, so it is kept readable in [one file](backend/app/rag/retrieve.py). |

The 75% and 85% come from 100 questions, each written by AI from a random story passage. "The right
text" means that passage or a chunk overlapping it. These questions share some words with their
passages, so real questions may gain less.

## Model choices

### Embeddings: `qwen3-embedding:4b`, running locally

Three models were compared before hybrid search was added. A hit means the passage a question was
written from was among the top 3 results.

| Model | 20 stories: passage found | 240 stories: passage found | 240 stories: right story found |
|---|---|---|---|
| **`qwen3-embedding:4b`** (2.5 GB, local) | 70% | **67%** | **83%** |
| `embeddinggemma` (0.6 GB, local) | 70% | 65% | 75% |
| `gemini-embedding-001` (API) | **78%** | not tested | not tested |

These are small tests, with 40 questions on 20 stories and 60 on all 240, so differences of a few points may be chance.

- **Why local:** there is no quota. Gemini did best on the small test, but its free limits made it
  slow: over 5 minutes for 20 stories. The local models embedded all 240 in under 6 minutes on a laptop
  with an RTX 4060 (8 GB).
- **Why Qwen:** it found the right story more often. It uses about 4 GB of graphics memory;
  `embeddinggemma` is a good choice for smaller machines.
- **No instruction prefix:** Qwen recommends adding an instruction to each question. Here that cut the
  hits from 67% to 35%, so questions are sent as they are.

### Answers: `gemini-3.5-flash-lite`

In a quick trial of the free Gemini models in December 2026, it was the only one that answered both test questions. It took
under 3 seconds, while stronger models took 35 seconds or more or failed under high demand. It runs
with *low* thinking, because on its default setting it wrongly said the sections had no answer.

Change `GENERATION_MODEL` at any time to use another Gemini model. Stored data isn't affected.

## Setup

You need:
- [uv](https://docs.astral.sh/uv/), which also installs Python 3.12
- Node 24 (with [nvm](https://github.com/nvm-sh/nvm), `nvm install` reads the version from `.nvmrc`)
- A [Neon](https://neon.tech) Postgres database
- A [Google AI Studio](https://aistudio.google.com) API key
- [Ollama](https://ollama.com), to embed locally

**1. Backend**

```bash
cd backend
cp .env.example .env
uv sync
```

Fill in `backend/.env`. To use the models described above:

```bash
DATABASE_URL=...        # Neon's pooled connection string
GEMINI_API_KEY=...
GENERATION_MODEL=gemini-3.5-flash-lite
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=qwen3-embedding:4b
```

Then download the embedding model and create the tables:

```bash
ollama pull qwen3-embedding:4b
uv run python -m app.migrate
```

To embed with Gemini instead, keep the `EMBEDDING_*` values from `.env.example`. `MIN_SIMILARITY` was
tuned for Qwen, so adjust it if good questions get "nothing relevant" or off-topic ones get through.

**2. Frontend**

```bash
cd frontend
nvm install
cp .env.example .env.local
npm ci
```

**3. Run both**, with Ollama running:

```bash
# Terminal 1, from backend/
uv run uvicorn app.main:create_app --factory --reload

# Terminal 2, from frontend/
npm run dev
```

Open http://localhost:3000. If something is wrong, http://localhost:8000/api/health says what.

**4. Import the stories** (optional). Clone the
[stories repo](https://github.com/ahnaf005/creative-story-generation-with-llm), then from `backend/`:

```bash
uv run python -m app.cli import-stories <path-to>/output/openai --dry-run   # only shows what it would do
uv run python -m app.cli import-stories <path-to>/output/openai
```

### Settings

All backend settings are in [`backend/.env.example`](backend/.env.example). The ones you may want to change:

| Setting | Default | Meaning |
|---|---|---|
| `MIN_SIMILARITY` | `0.45` | Below this, the app says it found nothing relevant. |
| `MAX_UPLOAD_MB` | `10` | Largest upload. Keep `NEXT_PUBLIC_MAX_UPLOAD_MB` in `frontend/.env.local` the same. |
| `EMBED_TPM_LIMIT`, `EMBED_RPM_LIMIT` | `30000`, `90` | Tokens and requests per minute when embedding with Gemini. |
| `FRONTEND_ORIGIN` | `http://localhost:3000` | The only website allowed to call the API. |

## Using it

### Command line

From `backend/`, each starting with `uv run python -m app.cli`:

| Command | What it does |
|---|---|
| `ask "Who is Miss Emily?"` | Answers in the terminal. Narrow it with `--collection`, `--plot` or `--model`. |
| `import-stories <folder>` | Imports stories and skips those already there. Narrow it with `--plots 1,2` or `--models gpt-5.5`. |
| `resume` | Finishes documents whose embedding was interrupted. |
| `reembed` | Embeds everything made by another model again. Add `--dry-run` to see how much first, or `--all` to redo everything. |

**To switch embedding models,** stop the API, change `EMBEDDING_PROVIDER` and `EMBEDDING_MODEL`, run
`reembed`, and start the API again. Until `reembed` has run, searches find nothing. The model must be able to
return 768 numbers; any other size also needs a database migration.

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Checks the database and settings. |
| `POST` | `/api/chat` | Answers a question. |
| `GET` | `/api/story-filters` | The plots and models to filter by. |
| `POST` | `/api/documents` | Uploads a file. |
| `GET` | `/api/documents` | Lists documents, with their status. |
| `GET` | `/api/documents/{id}` | One document with its chunks. |
| `DELETE` | `/api/documents/{id}` | Deletes a document. |

```bash
curl -F file=@notes.pdf http://localhost:8000/api/documents
curl http://localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"question": "Who is Miss Emily?", "collection": "stories"}'
```

While the API runs, http://localhost:8000/docs describes every field.

## Development

```bash
# backend/
uv run ruff check . && uv run mypy app && uv run pytest
uv run pytest -m db   # uses the real database, on temporary tables that are rolled back

# frontend/
npm run lint && npx tsc --noEmit
```

The full specification is in [CLAUDE.md](CLAUDE.md).

## Limitations

- **No accounts.** Anyone who can reach the API can read, add and delete documents. Run it on your own
  computer, not on the public internet.
- **Text leaves your computer.** Document text is stored in Neon, and each question is sent to Gemini
  with its 3 sections, even when embeddings are local. Google may use free-tier content to improve
  its products, so don't upload anything private.
- **Summaries are partial.** An answer only sees 3 sections, even when you ask about one document.
- **Versions can blend.** Each plot has 20 versions of its story, and an answer may mix details
  from several. Filter by plot and model, or ask about one document.
- **No scanned PDFs.** There is no text recognition (OCR).
