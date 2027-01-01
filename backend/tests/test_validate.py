import io
import shutil
import zipfile

import docx
import pytest

from app.ingest import validate
from app.ingest.parse import ParseError
from app.ingest.validate import OLD_OFFICE_MAGIC, validate_upload


def make_docx() -> bytes:
    buffer = io.BytesIO()
    docx.Document().save(buffer)
    return buffer.getvalue()


def make_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", "hi")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("name", "data", "expected"),
    [
        ("a.txt", b"Hello", "txt"),
        ("a.TXT", "Hello".encode("utf-16"), "txt"),
        ("a.b.pdf", b"%PDF-1.7 ...", "pdf"),
        ("a.docx", make_docx(), "docx"),
    ],
)
def test_valid(name: str, data: bytes, expected: str) -> None:
    assert validate_upload(name, data) == expected


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.exe", b"MZ", "Only"),
        ("noextension", b"x", "Only"),
        ("a.txt", b"", "empty"),
        ("a.txt", b"\x7fELF\x00\x01", "not a valid .txt"),
        ("a.pdf", b"Hello", "not a valid .pdf"),
        ("a.docx", b"Hello", "not a valid .docx"),
        ("a.docx", make_zip(), "not a valid .docx"),
    ],
)
def test_invalid(name: str, data: bytes, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        validate_upload(name, data)


def test_docx_that_unpacks_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validate, "MAX_UNZIPPED_BYTES", 100)
    with pytest.raises(ParseError, match="too large"):
        validate_upload("a.docx", make_docx())


def test_doc_needs_libreoffice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ParseError, match="Save it as .docx"):
        validate_upload("a.doc", OLD_OFFICE_MAGIC)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/soffice")
    assert validate_upload("a.doc", OLD_OFFICE_MAGIC + b"...") == "doc"
    with pytest.raises(ParseError, match="not a valid .doc"):
        validate_upload("a.doc", b"Hello")
