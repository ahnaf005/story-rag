"""Command-line jobs: uv run python -m app.cli <command>"""

import argparse
import asyncio
import logging

from app.config import get_settings
from app.db import create_pool
from app.ingest.embed import create_embedder
from app.ingest.pipeline import resume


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


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("resume", help="embed chunks that have no embedding yet")
    parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    raise SystemExit(asyncio.run(run_resume()))


if __name__ == "__main__":
    main()
