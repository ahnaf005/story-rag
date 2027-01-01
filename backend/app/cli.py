"""Command-line jobs: uv run python -m app.cli <command>"""

import argparse
import asyncio
import logging
import time
from pathlib import Path
from uuid import UUID

from app.config import Settings, get_settings
from app.db import Pool, create_pool, vector_column_dim
from app.ingest.embed import EmbeddingError, EmbeddingUnavailableError, create_embedder
from app.ingest.pipeline import (
    Replace,
    create_document,
    find_outdated,
    ingest_document,
    reembed_document,
    resume,
)
from app.ingest.stories import find_stories
from app.rag.answer import AnswerError, answer_question, create_answerer
from app.rag.retrieve import Scope


async def run_resume() -> int:
    settings = get_settings()
    async with create_pool(settings) as pool:
        done, failed = await resume(pool, create_embedder(settings))
    if not done and not failed:
        print("Nothing to resume.")
    else:
        print(f"{done} documents finished, {failed} failed.")
    if failed:
        print("Failed documents keep their progress. Run this again later.")
    return 1 if failed else 0


async def run_reembed(replace: Replace, dry_run: bool) -> int:
    settings = get_settings()
    async with create_pool(settings) as pool:
        dim = await vector_column_dim(pool)
        if dim != settings.embedding_dim:
            print(
                f"EMBEDDING_DIM is {settings.embedding_dim} but the database uses {dim}. "
                "Changing it needs a new migration first."
            )
            return 1
        embedder = create_embedder(settings)
        todo = await find_outdated(pool, embedder.model, replace)
        if not todo:
            print(f"Nothing to do: every chunk already uses {embedder.model}.")
            return 0
        chunks, tokens = sum(d.chunks for d in todo), sum(d.tokens for d in todo)
        print(_estimate(f"To embed: {len(todo)} documents", chunks, tokens, settings))
        if dry_run:
            print("Dry run: nothing was changed.")
            return 0

        started = time.monotonic()
        done = 0
        for number, document in enumerate(todo, start=1):
            error = await reembed_document(pool, embedder, document.id, replace)
            result = error or f"{document.chunks} chunks"
            print(f"[{number}/{len(todo)}] {document.title}: {result}")
            done += error is None
            if isinstance(error, EmbeddingUnavailableError):
                break
    print(f"Finished in {time.monotonic() - started:.0f} s: {done} of {len(todo)} documents.")
    if done < len(todo):
        print("The others keep their old embeddings. Run this again to finish.")
    return 0 if done == len(todo) else 1


async def run_import(
    root: Path, models: set[str] | None, plots: set[int] | None, dry_run: bool
) -> int:
    settings = get_settings()
    stories = find_stories(root, models, plots)
    if not stories:
        print(f"No matching stories in {root}. Expected plot1/<model>/simulation1/baseline.txt")
        return 1

    async with create_pool(settings) as pool:
        existing = await _existing(pool)
        # A document without chunks was interrupted before anything was saved, so redo it.
        todo = [s for s in stories if s.sha256 not in existing or not existing[s.sha256][1]]
        print(f"{len(stories)} stories found, {len(stories) - len(todo)} already imported.")
        chunks, tokens = sum(s.chunks for s in todo), sum(s.tokens for s in todo)
        print(_estimate(f"To import: {len(todo)} stories", chunks, tokens, settings))
        if dry_run:
            print("Dry run: nothing was imported.")
            return 0

        embedder = create_embedder(settings)
        started = time.monotonic()
        failed = 0
        for number, story in enumerate(todo, start=1):
            if story.sha256 in existing:
                document_id = existing[story.sha256][0]
            else:
                document_id = await create_document(
                    pool,
                    story.data,
                    title=story.title,
                    collection="stories",
                    source_type="txt",
                    filename=story.filename,
                    metadata=story.metadata,
                )
                existing[story.sha256] = (document_id, False)
            error = await ingest_document(pool, embedder, document_id, story.data, "txt")
            print(f"[{number}/{len(todo)}] {story.title}: {error or f'{story.chunks} chunks'}")
            failed += error is not None
            if isinstance(error, EmbeddingUnavailableError):
                print("Stopped. Run `resume`, then this command again, to finish.")
                break
    print(f"Finished in {time.monotonic() - started:.0f} s, {failed} failed.")
    return 1 if failed else 0


async def run_ask(question: str, scope: Scope) -> int:
    settings = get_settings()
    try:
        async with create_pool(settings) as pool:
            result = await answer_question(
                pool,
                create_embedder(settings),
                create_answerer(settings),
                settings.min_similarity,
                question,
                scope,
            )
    except (EmbeddingError, AnswerError) as exc:
        print(exc)
        return 1
    print(f"\n{result.answer}\n")
    for section in result.sections:
        place = f"section {section.chunk_index + 1}"
        if section.page_start:
            place = f"pages {section.page_start}-{section.page_end}"
        preview = " ".join(section.text.split())[:200]
        print(
            f"[{section.n}] {section.title}, {place} ({section.similarity:.2f})\n    {preview}..."
        )
    return 0


async def _existing(pool: Pool) -> dict[str, tuple[UUID, bool]]:
    """sha256 of every document, with its id and whether its chunks were saved."""
    async with pool.connection() as conn:
        cur = await conn.execute(
            "SELECT sha256, id, EXISTS (SELECT 1 FROM chunks WHERE document_id = d.id) "
            "FROM documents d"
        )
        return {row[0]: (row[1], row[2]) for row in await cur.fetchall()}


def _estimate(what: str, chunks: int, tokens: int, settings: Settings) -> str:
    text = f"{what}, {chunks} chunks, about {tokens:,} tokens"
    if settings.embedding_provider == "ollama":
        return f"{text}. Embedding runs locally with {settings.embedding_model}, without a quota."
    minutes = max(tokens / settings.embed_tpm_limit, chunks / settings.embed_rpm_limit)
    return f"{text}. At least {minutes:.0f} minutes at the Gemini limits; a daily one may add more."


def _csv(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def _csv_numbers(value: str) -> set[int]:
    return {int(item) for item in _csv(value)}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("resume", help="embed chunks that have no embedding yet")
    reembedder = commands.add_parser(
        "reembed", help="embed chunks made by another model again, with the current one"
    )
    reembedder.add_argument("--all", action="store_true", help="also redo the current model's")
    reembedder.add_argument("--dry-run", action="store_true", help="only show what would happen")
    importer = commands.add_parser("import-stories", help="import the generated stories")
    importer.add_argument("path", type=Path, help="the output/openai folder")
    importer.add_argument("--models", type=_csv, help="only these models, e.g. gpt-5.5,gpt-4.1")
    importer.add_argument("--plots", type=_csv_numbers, help="only these plots, e.g. 1,2")
    importer.add_argument("--dry-run", action="store_true", help="only show what would happen")
    asker = commands.add_parser("ask", help="ask a question about the documents")
    asker.add_argument("question")
    asker.add_argument("--collection", choices=["all", "stories", "uploads"], default="all")
    asker.add_argument("--plot", type=int, help="only stories of this plot")
    asker.add_argument("--model", help="only stories by this model, e.g. gpt-5.5")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    if args.command == "resume":
        raise SystemExit(asyncio.run(run_resume()))
    if args.command == "reembed":
        raise SystemExit(asyncio.run(run_reembed("all" if args.all else "outdated", args.dry_run)))
    if args.command == "ask":
        scope = Scope(collection=args.collection, plot=args.plot, model=args.model)
        raise SystemExit(asyncio.run(run_ask(args.question, scope)))
    raise SystemExit(asyncio.run(run_import(args.path, args.models, args.plots, args.dry_run)))


if __name__ == "__main__":
    main()
