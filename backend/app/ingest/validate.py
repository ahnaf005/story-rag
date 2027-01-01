"""Check that an uploaded file really is what its name says, before storing anything."""

import io
import shutil
import zipfile
from pathlib import PurePath

from app.ingest.parse import NO_DOC_SUPPORT, ParseError, SourceType

SOURCE_TYPES: dict[str, SourceType] = {".txt": "txt", ".docx": "docx", ".doc": "doc", ".pdf": "pdf"}
MAX_UNZIPPED_BYTES = 100 * 1024 * 1024  # stops small files that unpack to gigabytes
OLD_OFFICE_MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")
UTF16_MARKS = (b"\xff\xfe", b"\xfe\xff")


def validate_upload(filename: str, data: bytes) -> SourceType:
    """Return the file's type, or raise ParseError with a message for the user."""
    source_type = SOURCE_TYPES.get(PurePath(filename).suffix.lower())
    if source_type is None:
        raise ParseError("Only .txt, .docx, .doc and .pdf files are supported.")
    if not data:
        raise ParseError("This file is empty.")
    if source_type == "doc" and not shutil.which("soffice"):
        raise ParseError(NO_DOC_SUPPORT)
    if not _matches(source_type, data):
        raise ParseError(f"This file's content is not a valid .{source_type} file.")
    return source_type


def _matches(source_type: SourceType, data: bytes) -> bool:
    match source_type:
        case "pdf":
            return b"%PDF-" in data[:1024]
        case "doc":
            return data.startswith(OLD_OFFICE_MAGIC)
        case "docx":
            return _is_docx(data)
        case "txt":
            return b"\x00" not in data or data.startswith(UTF16_MARKS)


def _is_docx(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            size = sum(info.file_size for info in archive.infolist())
    except (zipfile.BadZipFile, ValueError, NotImplementedError):
        return False
    if size > MAX_UNZIPPED_BYTES:
        raise ParseError("This Word file is too large once unpacked.")
    return {"[Content_Types].xml", "word/document.xml"} <= names
