import pytest

from app.ingest.chunk import (
    OVERLAP_CHARS,
    TARGET_CHARS,
    Chunk,
    chunk_blocks,
    estimate_tokens,
    full_text,
)
from app.ingest.parse import Block


def paragraph(n: int, sentences: int = 8) -> str:
    return " ".join(f"Paragraph {n} has sentence number {i} right here." for i in range(sentences))


def check(blocks: list[Block], chunks: list[Chunk]) -> None:
    """Rules that hold for any input: exact offsets, bounded size, nothing lost."""
    text = full_text(blocks)
    covered = 0
    for chunk in chunks:
        assert chunk.text == text[chunk.char_start : chunk.char_end]
        assert chunk.text.strip()
        assert chunk.token_estimate <= 701
        assert not text[covered : chunk.char_start].strip()
        assert chunk.char_end > covered
        covered = chunk.char_end
    assert covered == len(text)


def test_estimate_rounds_up() -> None:
    assert [estimate_tokens("x" * n) for n in (0, 1, 4, 5)] == [0, 1, 1, 2]


def test_nothing_in_nothing_out() -> None:
    assert chunk_blocks([]) == []


def test_short_document_is_one_chunk() -> None:
    blocks = [Block("One."), Block("Two.")]
    assert chunk_blocks(blocks) == [Chunk("One.\n\nTwo.", 0, 10, None, None)]


def test_chunks_end_at_paragraphs_and_overlap() -> None:
    blocks = [Block(paragraph(n)) for n in range(30)]
    chunks = chunk_blocks(blocks)
    check(blocks, chunks)
    assert len(chunks) > 3
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert any(before.text.endswith(block.text) for block in blocks)
        overlap = before.char_end - after.char_start
        assert OVERLAP_CHARS / 2 < overlap <= OVERLAP_CHARS
        assert after.text.startswith("Paragraph")


def test_long_paragraph_splits_between_sentences() -> None:
    blocks = [Block("Short intro."), Block(paragraph(1, sentences=200)), Block("Short end.")]
    chunks = chunk_blocks(blocks)
    check(blocks, chunks)
    assert len(chunks) > 3
    assert all(chunk.text.endswith(".") for chunk in chunks)


@pytest.mark.parametrize("text", ["word " * 3000, "x" * 10_000, "这是一个句子。" * 1000])
def test_text_without_normal_sentences(text: str) -> None:
    blocks = [Block(text.strip())]
    chunks = chunk_blocks(blocks)
    check(blocks, chunks)
    assert len(chunks) > 1


def test_small_chunk_joins_a_large_paragraph() -> None:
    blocks = [Block("Tiny."), Block("y" * TARGET_CHARS)]
    chunks = chunk_blocks(blocks)
    check(blocks, chunks)
    assert len(chunks) == 1


def test_heading_starts_a_new_chunk_without_overlap() -> None:
    blocks = [Block(paragraph(1, 20)), Block("Part Two", heading=True), Block(paragraph(2))]
    chunks = chunk_blocks(blocks)
    check(blocks, chunks)
    assert [c.text.split("\n\n")[0] for c in chunks] == [blocks[0].text, "Part Two"]


def test_consecutive_headings_stay_together() -> None:
    blocks = [Block("Book", heading=True), Block("Chapter", heading=True), Block("Text.")]
    assert len(chunk_blocks(blocks)) == 1


def test_page_ranges() -> None:
    blocks = [Block(paragraph(page), page=page) for page in range(1, 13)]
    chunks = chunk_blocks(blocks)
    check(blocks, chunks)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 12
    for chunk in chunks:
        assert chunk.page_start is not None and chunk.page_end is not None
        for page in range(1, 13):
            inside = chunk.page_start <= page <= chunk.page_end
            assert (f"Paragraph {page} " in chunk.text) is inside
