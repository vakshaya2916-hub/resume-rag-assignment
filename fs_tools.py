"""File-system tools for an LLM-powered resume assistant.

The public functions in this module are intentionally simple and JSON-serializable
so they can be exposed directly as function-calling tools to an LLM.

Supported input formats:
- PDF  (.pdf) using pypdf
- Text (.txt) using safe, multi-encoding decoding
- Word (.docx) using python-docx

No function raises an expected file/validation error to its caller. Instead, errors
are converted into structured dictionaries that an LLM or application can inspect.
"""

from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader

SUPPORTED_READ_EXTENSIONS = {".pdf", ".txt", ".docx"}
_TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252")
_CONTEXT_LINES = 1
_CONTEXT_CHARS = 140


def _clean_extracted_text(text: str) -> str:
    """Normalize parser artifacts while preserving readable line structure."""

    # Some PDF fonts map bullet glyphs to DEL or other C0 control characters.
    text = text.replace("\x7f", "-").replace("\u00a0", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def _iso_utc(timestamp: float) -> str:
    """Convert a POSIX timestamp to an ISO-8601 UTC string."""

    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _base_metadata(path: Path) -> dict[str, Any]:
    """Return metadata that is available for an existing path."""

    stat = path.stat()
    return {
        "name": path.name,
        "path": str(path.resolve()),
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_at": _iso_utc(stat.st_mtime),
    }


def _error_response(
    operation: str,
    path: Path | None,
    exc: Exception | str,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a consistent, JSON-serializable error response."""

    message = str(exc)
    error_type = exc.__class__.__name__ if isinstance(exc, Exception) else "ToolError"
    response: dict[str, Any] = {
        "success": False,
        "operation": operation,
        "error": {
            "type": error_type,
            "message": message,
        },
    }
    if path is not None:
        response["filepath"] = str(path)
    if extra:
        response.update(extra)
    return response


def _decode_text_file(path: Path) -> tuple[str, str]:
    """Decode a text file using a small, deterministic encoding fallback list."""

    raw = path.read_bytes()
    last_error: UnicodeDecodeError | None = None
    for encoding in _TEXT_ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


def _extract_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    """Extract text and PDF-specific metadata from a PDF file."""

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        # Some PDFs are marked encrypted but allow an empty password.
        result = reader.decrypt("")
        if result == 0:
            raise PermissionError("The PDF is encrypted and cannot be read without a password.")

    page_texts: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        page_texts.append(text.strip())

    document_metadata: dict[str, str] = {}
    if reader.metadata:
        for key, value in reader.metadata.items():
            if value is not None:
                document_metadata[str(key).lstrip("/")] = str(value)

    return "\n\n".join(page_texts).strip(), {
        "page_count": len(reader.pages),
        "pdf_metadata": document_metadata,
    }


def _extract_docx(path: Path) -> tuple[str, dict[str, Any]]:
    """Extract paragraphs and table text from a DOCX file."""

    document = Document(str(path))
    chunks: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            chunks.append(text)

    table_cell_count = 0
    for table_index, table in enumerate(document.tables, start=1):
        table_rows: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            table_cell_count += len(cells)
            table_rows.append(" | ".join(cells))
        if table_rows:
            chunks.append(f"[Table {table_index}]\n" + "\n".join(table_rows))

    return "\n".join(chunks).strip(), {
        "paragraph_count": len(document.paragraphs),
        "table_count": len(document.tables),
        "table_cell_count": table_cell_count,
    }


def read_file(filepath: str) -> dict[str, Any]:
    """Read a PDF, TXT, or DOCX resume and return text plus metadata.

    Args:
        filepath: Path to a supported resume file.

    Returns:
        A dictionary containing ``success``, ``content``, and ``metadata`` on
        success. Expected failures are returned as structured error dictionaries.
    """

    path = Path(filepath).expanduser()
    try:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise IsADirectoryError(f"Expected a file but received: {path}")

        extension = path.suffix.lower()
        if extension not in SUPPORTED_READ_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_READ_EXTENSIONS))
            raise ValueError(f"Unsupported file type '{extension}'. Supported: {supported}")

        metadata = _base_metadata(path)
        extractor_metadata: dict[str, Any] = {}

        if extension == ".txt":
            content, encoding = _decode_text_file(path)
            extractor_metadata["encoding"] = encoding
        elif extension == ".pdf":
            content, extractor_metadata = _extract_pdf(path)
        else:  # .docx
            content, extractor_metadata = _extract_docx(path)

        content = _clean_extracted_text(content)
        metadata.update(extractor_metadata)
        metadata.update(
            {
                "character_count": len(content),
                "word_count": len(content.split()),
                "is_empty": not bool(content.strip()),
            }
        )

        return {
            "success": True,
            "operation": "read_file",
            "content": content,
            "metadata": metadata,
            "error": None,
        }
    except Exception as exc:  # convert expected I/O/parser failures to data
        return _error_response("read_file", path, exc)


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """List files in a directory, optionally filtering by one extension.

    The listing is non-recursive and sorted case-insensitively by file name.

    Args:
        directory: Directory to inspect.
        extension: Optional extension such as ``.pdf`` or ``pdf``.

    Returns:
        A list of metadata dictionaries. If the directory cannot be listed, a
        one-item list containing a structured error is returned so the function
        preserves its required list return type.
    """

    path = Path(directory).expanduser()
    try:
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"Expected a directory but received: {path}")

        normalized_extension: str | None = None
        if extension:
            normalized_extension = extension.strip().lower()
            if not normalized_extension.startswith("."):
                normalized_extension = f".{normalized_extension}"

        results: list[dict[str, Any]] = []
        for child in sorted(path.iterdir(), key=lambda item: item.name.lower()):
            if not child.is_file():
                continue
            if normalized_extension and child.suffix.lower() != normalized_extension:
                continue

            metadata = _base_metadata(child)
            metadata.update(
                {
                    "success": True,
                    "operation": "list_files",
                    "supported_resume_type": child.suffix.lower()
                    in SUPPORTED_READ_EXTENSIONS,
                }
            )
            results.append(metadata)
        return results
    except Exception as exc:
        return [
            _error_response(
                "list_files",
                path,
                exc,
                extra={"directory": str(path), "extension_filter": extension},
            )
        ]


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """Write UTF-8 text to a file, creating parent directories if necessary.

    The write is atomic within the target directory: content is first written to
    a temporary file and then moved into place with ``os.replace``.

    Args:
        filepath: Destination file path.
        content: Text content to write.

    Returns:
        A success/failure dictionary with metadata about the written file.
    """

    path = Path(filepath).expanduser()
    temp_path: Path | None = None
    try:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if path.exists() and path.is_dir():
            raise IsADirectoryError(f"Cannot write text to a directory: {path}")

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_file.write(content)
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temp_path = Path(temp_file.name)

        os.replace(temp_path, path)
        temp_path = None
        metadata = _base_metadata(path)
        metadata.update(
            {
                "encoding": "utf-8",
                "character_count": len(content),
                "word_count": len(content.split()),
            }
        )
        return {
            "success": True,
            "operation": "write_file",
            "message": f"Wrote {metadata['size_bytes']} bytes to {path}",
            "metadata": metadata,
            "error": None,
        }
    except Exception as exc:
        return _error_response("write_file", path, exc)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _line_context(lines: list[str], line_index: int) -> str:
    """Return the matching line plus one surrounding line on each side."""

    start = max(0, line_index - _CONTEXT_LINES)
    end = min(len(lines), line_index + _CONTEXT_LINES + 1)
    numbered = [f"{index + 1}: {lines[index]}" for index in range(start, end)]
    context = "\n".join(numbered)
    if len(context) > _CONTEXT_CHARS * 3:
        context = context[: _CONTEXT_CHARS * 3].rstrip() + "..."
    return context


def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
    """Search for a keyword in a supported file, case-insensitively.

    Each occurrence includes a line number, character column, and nearby lines.
    The keyword is treated literally rather than as a regular expression.

    Args:
        filepath: Path to a PDF, TXT, or DOCX file.
        keyword: Literal text to locate.

    Returns:
        A dictionary containing match count and contextual match records.
    """

    path = Path(filepath).expanduser()
    if not isinstance(keyword, str) or not keyword.strip():
        return _error_response(
            "search_in_file",
            path,
            ValueError("keyword must be a non-empty string"),
        )

    read_result = read_file(str(path))
    if not read_result.get("success"):
        return {
            "success": False,
            "operation": "search_in_file",
            "filepath": str(path),
            "keyword": keyword,
            "matches": [],
            "match_count": 0,
            "error": read_result.get("error"),
        }

    content = str(read_result["content"])
    lines = content.splitlines() or [content]
    pattern = re.compile(re.escape(keyword), flags=re.IGNORECASE)
    matches: list[dict[str, Any]] = []

    for line_index, line in enumerate(lines):
        for match in pattern.finditer(line):
            snippet_start = max(0, match.start() - _CONTEXT_CHARS)
            snippet_end = min(len(line), match.end() + _CONTEXT_CHARS)
            snippet = line[snippet_start:snippet_end]
            if snippet_start > 0:
                snippet = "..." + snippet
            if snippet_end < len(line):
                snippet += "..."

            matches.append(
                {
                    "line_number": line_index + 1,
                    "column": match.start() + 1,
                    "matched_text": match.group(0),
                    "snippet": snippet,
                    "context": _line_context(lines, line_index),
                }
            )

    return {
        "success": True,
        "operation": "search_in_file",
        "filepath": str(path.resolve()),
        "keyword": keyword,
        "case_sensitive": False,
        "match_count": len(matches),
        "matches": matches,
        "metadata": read_result["metadata"],
        "error": None,
    }
