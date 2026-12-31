import io
import shutil
import subprocess
from pathlib import Path
from typing import Any

import docx
import pymupdf
import pytest

from app.ingest.parse import Block, ParseError, parse

SENTENCE = "The lighthouse keeper wound the clock every evening before the lamp was lit. "


def make_pdf(pages: list[str], **save_args: Any) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        pdf.new_page().insert_textbox(pymupdf.Rect(72, 72, 300, 700), text)
    return bytes(pdf.tobytes(**save_args))


def make_docx() -> bytes:
    document = docx.Document()
    document.add_heading("Chapter One", level=1)
    document.add_paragraph("First paragraph.")
    document.add_paragraph("   ")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Name", "Mara"
    document.add_paragraph("After the table.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_txt_splits_on_blank_lines() -> None:
    parsed = parse(b"One\r\nstill one.\r\n\r\n  \r\nTwo.\x00\r\n", "txt")
    assert parsed.blocks == [Block("One\nstill one."), Block("Two.")]
    assert parsed.title is None


@pytest.mark.parametrize("line", ["### The Blue Bowl", "## The Blue Bowl", "**The Blue Bowl**"])
def test_txt_title_is_removed_from_text(line: str) -> None:
    parsed = parse(f"{line}\n\nIt was blue.".encode(), "txt")
    assert parsed.title == "The Blue Bowl"
    assert parsed.blocks == [Block("It was blue.")]


@pytest.mark.parametrize("text", ["**Stop** she said.", "#hashtag first"])
def test_txt_ordinary_first_line_is_not_a_title(text: str) -> None:
    parsed = parse(text.encode(), "txt")
    assert parsed.title is None
    assert parsed.blocks == [Block(text)]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_txt_encodings(encoding: str) -> None:
    text = "The café was “closed” — naïve visitors waited outside. " * 5
    assert parse(text.encode(encoding), "txt").blocks == [Block(text.strip())]


@pytest.mark.parametrize(
    ("encoding", "text"),
    [
        ("cp1250", "Zażółć gęślą jaźń, a potem wróć do domu, gdzie czekają świąteczne pierogi."),
        ("cp1251", "Старый смотритель маяка каждый вечер заводил часы и зажигал лампу."),
    ],
)
def test_txt_other_legacy_encodings(encoding: str, text: str) -> None:
    assert parse(text.encode(encoding), "txt").blocks == [Block(text)]


def test_docx_keeps_order_headings_and_tables() -> None:
    assert parse(make_docx(), "docx").blocks == [
        Block("Chapter One", heading=True),
        Block("First paragraph."),
        Block("Name | Mara"),
        Block("After the table."),
    ]


def test_pdf_keeps_page_numbers_and_unwraps_lines() -> None:
    parsed = parse(make_pdf([SENTENCE * 3, "Second page. " + SENTENCE * 2]), "pdf")
    assert parsed.page_count == 2
    assert {b.page for b in parsed.blocks} == {1, 2}
    page_one = " ".join(b.text for b in parsed.blocks if b.page == 1)
    assert page_one == (SENTENCE * 3).strip()


def test_scanned_pdf_is_rejected() -> None:
    pdf = pymupdf.open()
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50))
    image.clear_with(200)
    for _ in range(2):
        page = pdf.new_page()
        page.insert_image(page.rect, pixmap=image)
    with pytest.raises(ParseError, match="scanned PDF"):
        parse(pdf.tobytes(), "pdf")


def test_protected_pdf_is_rejected() -> None:
    data = make_pdf([SENTENCE], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="p", owner_pw="o")
    with pytest.raises(ParseError, match="password"):
        parse(data, "pdf")


@pytest.mark.parametrize("source_type", ["pdf", "docx"])
@pytest.mark.parametrize("data", [b"", b"not really this format"])
def test_damaged_files_are_rejected(source_type: Any, data: bytes) -> None:
    with pytest.raises(ParseError, match="damaged"):
        parse(data, source_type)


def test_empty_txt_is_rejected() -> None:
    with pytest.raises(ParseError, match="No text"):
        parse(b" \n\n ", "txt")


def test_doc_without_libreoffice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ParseError, match="Save it as .docx"):
        parse(b"x", "doc")


def test_doc_is_converted(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> None:
        Path(command[-1]).with_suffix(".docx").write_bytes(make_docx())

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/soffice")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert parse(b"x", "doc").blocks[1] == Block("First paragraph.")


def test_doc_conversion_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(command, 60)

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/soffice")
    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ParseError, match="could not be converted"):
        parse(b"x", "doc")
