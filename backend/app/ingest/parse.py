"""Turn an uploaded file into text blocks (roughly paragraphs) with their locations."""

import io
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import docx
import pymupdf
from charset_normalizer import from_bytes
from docx.table import Table

SourceType = Literal["txt", "docx", "doc", "pdf"]

MIN_PDF_CHARS_PER_PAGE = 50
SOFFICE_TIMEOUT_SECONDS = 60
NO_DOC_SUPPORT = "Old .doc files are not supported here. Save it as .docx and upload again."
# A first line that is only "### Title" or "**Title**".
TITLE_LINE = re.compile(
    r"\s*(?:#{1,6}[ \t]+(?P<hash>[^\n]+)|\*\*(?P<bold>[^*\n]+)\*\*)[ \t]*(?:\n|$)"
)


class ParseError(Exception):
    """The file can't be used. The message is safe to show to the user."""


@dataclass(frozen=True)
class Block:
    text: str
    page: int | None = None  # 1-based, PDF only
    heading: bool = False


@dataclass(frozen=True)
class ParsedDocument:
    blocks: list[Block]
    title: str | None = None
    page_count: int | None = None


def parse(data: bytes, source_type: SourceType) -> ParsedDocument:
    match source_type:
        case "txt":
            parsed = _parse_txt(data)
        case "docx":
            parsed = _parse_docx(data)
        case "doc":
            parsed = _parse_docx(_doc_to_docx(data))
        case "pdf":
            parsed = _parse_pdf(data)
    if not parsed.blocks:
        raise ParseError("No text was found in this file.")
    return parsed


def _clean(text: str) -> str:
    return text.replace("\x00", "").strip()  # Postgres text can't hold NUL characters


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        matches = from_bytes(data)
    best = matches.best()
    if best is None:
        raise ParseError("Could not detect this file's text encoding. Save it as UTF-8.")
    # Western and Central European text often tie; Western is far more common.
    for match in matches:
        tied = (match.chaos, match.coherence) == (best.chaos, best.coherence)
        if match.encoding == "cp1252" and tied:
            return str(match)
    return str(best)


def _parse_txt(data: bytes) -> ParsedDocument:
    text = _decode(data).replace("\r\n", "\n").replace("\r", "\n")
    title = None
    if match := TITLE_LINE.match(text):
        title = (match["hash"] or match["bold"]).strip(" \t*#") or None
        text = text[match.end() :]
    paragraphs = (_clean(p) for p in re.split(r"\n\s*\n", text))
    return ParsedDocument([Block(p) for p in paragraphs if p], title=title)


def _parse_docx(data: bytes) -> ParsedDocument:
    try:
        content = list(docx.Document(io.BytesIO(data)).iter_inner_content())
    except Exception as exc:  # python-docx leaks zip, XML and key errors for bad files
        raise ParseError("This Word file is damaged or is not a .docx file.") from exc

    blocks = []
    for item in content:
        if isinstance(item, Table):
            rows = (" | ".join(cell.text.strip() for cell in row.cells) for row in item.rows)
            text, heading = _clean("\n".join(row for row in rows if row.strip(" |"))), False
        else:
            text = _clean(item.text)
            heading = bool(item.style and (item.style.name or "").startswith("Heading"))
        if text:
            blocks.append(Block(text, heading=heading))
    return ParsedDocument(blocks)


def _doc_to_docx(data: bytes) -> bytes:
    soffice = shutil.which("soffice")
    if not soffice:
        raise ParseError(NO_DOC_SUPPORT)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.doc"
        source.write_bytes(data)
        # A private profile lets conversions run at the same time.
        profile = f"-env:UserInstallation={(Path(tmp) / 'profile').as_uri()}"
        command = [soffice, profile, "--headless", "--convert-to", "docx", "--outdir", tmp]
        try:
            subprocess.run(
                [*command, str(source)],
                check=True,
                capture_output=True,
                timeout=SOFFICE_TIMEOUT_SECONDS,
            )
            return source.with_suffix(".docx").read_bytes()
        except (subprocess.SubprocessError, OSError) as exc:
            raise ParseError(
                "This .doc file could not be converted. Save it as .docx and upload again."
            ) from exc


def _parse_pdf(data: bytes) -> ParsedDocument:
    flags = pymupdf.TEXTFLAGS_BLOCKS | pymupdf.TEXT_DEHYPHENATE
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:  # type: ignore[no-untyped-call]
            if pdf.needs_pass:
                raise ParseError("This PDF is password-protected. Remove the password first.")
            page_count = pdf.page_count
            blocks = [
                Block(text, page=number)
                for number, page in enumerate(pdf, start=1)
                for raw in page.get_text("blocks", flags=flags)
                # raw[4] is the text; joining undoes the line wrapping inside a block
                if (text := _clean(" ".join(raw[4].split())))
            ]
    except (RuntimeError, ValueError) as exc:  # pymupdf's file errors are RuntimeErrors
        raise ParseError("This PDF is damaged or is not a PDF file.") from exc

    if sum(len(b.text) for b in blocks) < MIN_PDF_CHARS_PER_PAGE * page_count:
        raise ParseError("This looks like a scanned PDF; only text-based PDFs are supported.")
    return ParsedDocument(blocks, page_count=page_count)
