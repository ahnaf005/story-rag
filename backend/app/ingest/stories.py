"""Find the generated stories: plot<P>/<model>/simulation<S>/<condition>.txt"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ingest.chunk import chunk_blocks
from app.ingest.parse import parse

STORY_PATH = re.compile(
    r"plot(?P<plot>\d+)/(?P<model>[^/]+)/simulation(?P<sim>\d+)/"
    r"(?P<condition>baseline|free_indirect_discourse)\.txt"
)


@dataclass(frozen=True)
class Story:
    data: bytes
    sha256: str
    filename: str
    title: str
    metadata: dict[str, Any]
    tokens: int
    chunks: int


def find_stories(
    root: Path, models: set[str] | None = None, plots: set[int] | None = None
) -> list[Story]:
    """Read every matching story, ordered by plot, model, simulation and condition."""
    found = []
    for path in root.glob("plot*/*/simulation*/*.txt"):
        filename = path.relative_to(root).as_posix()
        if not (match := STORY_PATH.fullmatch(filename)):
            continue
        plot, model, sim = int(match["plot"]), match["model"], int(match["sim"])
        if (models and model not in models) or (plots and plot not in plots):
            continue
        condition = "baseline" if match["condition"] == "baseline" else "fid"
        found.append(((plot, model, sim, condition), path, filename))
    return [_read(path, filename, *key) for key, path, filename in sorted(found)]


def _read(path: Path, filename: str, plot: int, model: str, sim: int, condition: str) -> Story:
    data = path.read_bytes()
    parsed = parse(data, "txt")
    chunks = chunk_blocks(parsed.blocks)
    label = f"Plot {plot} · {model} · sim {sim} · {condition}"
    return Story(
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        filename=filename,
        title=f"{parsed.title} · {label}" if parsed.title else label,
        metadata={"plot": plot, "model": model, "sim": sim, "condition": condition},
        tokens=sum(chunk.token_estimate for chunk in chunks),
        chunks=len(chunks),
    )
