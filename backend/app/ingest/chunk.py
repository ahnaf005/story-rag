"""Pack text blocks into overlapping chunks of about 600 tokens."""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from app.ingest.parse import Block

CHARS_PER_TOKEN = 4
TARGET_CHARS = 600 * CHARS_PER_TOKEN
OVERLAP_CHARS = 100 * CHARS_PER_TOKEN
# A heading starts a new chunk only once the current one is this long, to avoid tiny chunks.
MIN_SECTION_CHARS = 150 * CHARS_PER_TOKEN
SEPARATOR = "\n\n"

# End punctuation, any closing quotes, then a space. CJK text has no space after it.
SENTENCE_END = re.compile(r"""[.!?…।]+["'”’)\]»]*\s+|[。！？]+["'”’」』）]*\s*""")

Span = tuple[int, int]


@dataclass(frozen=True)
class Chunk:
    """`text` is always `full_text(blocks)[char_start:char_end]`."""

    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


def estimate_tokens(text: str) -> int:
    return -(-len(text) // CHARS_PER_TOKEN)  # round up


def full_text(blocks: list[Block]) -> str:
    return SEPARATOR.join(block.text for block in blocks)


def _sentences(text: str) -> Iterator[Span]:
    """Sentence spans, cutting any sentence longer than a whole chunk."""
    ends = [match.end() for match in SENTENCE_END.finditer(text)]
    start = 0
    for end in [*ends, len(text)]:
        while end - start > TARGET_CHARS:
            limit = start + TARGET_CHARS
            space = text.rfind(" ", start + 1, limit)
            cut = space + 1 if space != -1 else limit
            yield start, cut
            start = cut
        if end > start:
            yield start, end
        start = end


def chunk_blocks(blocks: list[Block]) -> list[Chunk]:
    text = full_text(blocks)
    block_spans: list[Span] = []
    sentence_starts: list[int] = []
    pieces: list[tuple[int, int, bool]] = []  # start, end, is heading
    offset = 0
    for block in blocks:
        end = offset + len(block.text)
        sentences = [(offset + s, offset + e) for s, e in _sentences(block.text)]
        block_spans.append((offset, end))
        sentence_starts += [s for s, _ in sentences]
        whole = len(block.text) <= TARGET_CHARS
        pieces += [(s, e, block.heading) for s, e in ([(offset, end)] if whole else sentences)]
        offset = end + len(SEPARATOR)

    # Each chunk is at most one overlap plus one target long (about 700 tokens).
    spans: list[Span] = []
    start = end = 0
    for piece_start, piece_end, heading in pieces:
        length = end - start
        if heading and length >= MIN_SECTION_CHARS:
            spans.append((start, end))
            start = piece_start
        elif piece_end - start > TARGET_CHARS and length > OVERLAP_CHARS:
            spans.append((start, end))
            # Repeat the last few whole sentences, up to the overlap size.
            overlap = (s for s in sentence_starts if end - OVERLAP_CHARS <= s < end)
            start = next(overlap, piece_start)
        end = piece_end
    if end > start:
        spans.append((start, end))

    return [_make_chunk(text, span, blocks, block_spans) for span in spans]


def _make_chunk(text: str, span: Span, blocks: list[Block], block_spans: list[Span]) -> Chunk:
    start, end = span
    content = text[start:end].rstrip()
    end = start + len(content)
    pages = [
        block.page
        for block, (block_start, block_end) in zip(blocks, block_spans, strict=True)
        if block.page is not None and block_start < end and block_end > start
    ]
    return Chunk(content, start, end, min(pages, default=None), max(pages, default=None))
