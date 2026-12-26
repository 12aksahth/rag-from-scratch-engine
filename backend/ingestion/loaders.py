"""Document loaders for PDF, DOCX, TXT, and Markdown files."""

from __future__ import annotations

import zipfile
from abc import ABC, abstractmethod
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from backend.ingestion.models import (
    CorruptedDocumentError,
    Document,
    DocumentMetadata,
    EmptyDocumentError,
    FileSizeLimitError,
    IngestionError,
    UnsupportedFormatError,
)

DEFAULT_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB


def _validate_file(path: Path, max_file_size_bytes: int) -> int:
    """Validate that a path points to a readable, non-empty, size-bounded file."""
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    if not path.is_file():
        raise IngestionError(f"Path is not a regular file: {path}")
    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise EmptyDocumentError(f"File {path.name!r} is 0 bytes.")
    if size_bytes > max_file_size_bytes:
        raise FileSizeLimitError(
            f"File {path.name!r} ({size_bytes} bytes) exceeds limit of {max_file_size_bytes} bytes."
        )
    return size_bytes


class BaseLoader(ABC):
    """Abstract base class for document loaders."""

    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def load(
        self,
        file_path: str | Path,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        """Load a file into one or more Document objects."""


class TextLoader(BaseLoader):
    """Loader for plain-text (.txt) files."""

    supported_extensions = (".txt",)
    file_type = "txt"

    def load(
        self,
        file_path: str | Path,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        path = Path(file_path).resolve()
        size_bytes = _validate_file(path, max_file_size_bytes)

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise CorruptedDocumentError(
                f"Failed to decode {path.name!r} as UTF-8 text: {exc}"
            ) from exc
        except OSError as exc:
            raise IngestionError(f"Failed to read {path.name!r}: {exc}") from exc

        if not content.strip():
            raise EmptyDocumentError(f"Text file {path.name!r} contains only whitespace.")

        metadata = DocumentMetadata(
            filename=path.name,
            source_path=str(path),
            file_type=self.file_type,
            file_size_bytes=size_bytes,
        )
        return [Document(text=content, metadata=metadata)]


class MarkdownLoader(TextLoader):
    """Loader for Markdown (.md, .markdown) files."""

    supported_extensions = (".md", ".markdown")
    file_type = "markdown"


class PDFLoader(BaseLoader):
    """Loader for PDF (.pdf) files preserving page numbers."""

    supported_extensions = (".pdf",)

    def load(
        self,
        file_path: str | Path,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        path = Path(file_path).resolve()
        size_bytes = _validate_file(path, max_file_size_bytes)

        try:
            reader = PdfReader(str(path))
            total_pages = len(reader.pages)
            documents: list[Document] = []
            for idx, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if not page_text.strip():
                    continue
                metadata = DocumentMetadata(
                    filename=path.name,
                    source_path=str(path),
                    file_type="pdf",
                    file_size_bytes=size_bytes,
                    page_number=idx,
                    total_pages=total_pages,
                )
                documents.append(Document(text=page_text, metadata=metadata))
        except (PdfReadError, ValueError, KeyError, TypeError) as exc:
            raise CorruptedDocumentError(f"Failed to parse PDF {path.name!r}: {exc}") from exc
        except EmptyDocumentError:
            raise
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Unexpected error reading PDF {path.name!r}: {exc}"
            ) from exc

        if not documents:
            raise EmptyDocumentError(f"PDF {path.name!r} contains no extractable text.")

        return documents


class DOCXLoader(BaseLoader):
    """Loader for Microsoft Word (.docx) files."""

    supported_extensions = (".docx",)

    def load(
        self,
        file_path: str | Path,
        *,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    ) -> list[Document]:
        path = Path(file_path).resolve()
        size_bytes = _validate_file(path, max_file_size_bytes)

        try:
            docx_doc = DocxDocument(str(path))
            parts: list[str] = [p.text for p in docx_doc.paragraphs if p.text and p.text.strip()]
            for table in docx_doc.tables:
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        parts.append(" | ".join(row_cells))
        except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
            raise CorruptedDocumentError(f"Failed to parse DOCX {path.name!r}: {exc}") from exc
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Unexpected error reading DOCX {path.name!r}: {exc}"
            ) from exc

        combined = "\n".join(parts)
        if not combined.strip():
            raise EmptyDocumentError(f"DOCX {path.name!r} contains no extractable text.")

        metadata = DocumentMetadata(
            filename=path.name,
            source_path=str(path),
            file_type="docx",
            file_size_bytes=size_bytes,
            extra={"paragraph_count": len(docx_doc.paragraphs)},
        )
        return [Document(text=combined, metadata=metadata)]


_LOADER_BY_EXT: dict[str, BaseLoader] = {
    ".txt": TextLoader(),
    ".md": MarkdownLoader(),
    ".markdown": MarkdownLoader(),
    ".pdf": PDFLoader(),
    ".docx": DOCXLoader(),
}

SUPPORTED_EXTENSIONS = frozenset(_LOADER_BY_EXT.keys())


def load_document(
    file_path: str | Path,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> list[Document]:
    """Load a single supported document by dispatching on its file extension."""
    path = Path(file_path)
    ext = path.suffix.lower()
    loader = _LOADER_BY_EXT.get(ext)
    if loader is None:
        raise UnsupportedFormatError(
            f"Unsupported file extension {ext!r} for {path.name!r}. "
            f"Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return loader.load(path, max_file_size_bytes=max_file_size_bytes)


def load_directory(
    directory: str | Path,
    *,
    recursive: bool = False,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> list[Document]:
    """Load all supported documents from a directory in deterministic sorted order."""
    dir_path = Path(directory).resolve()
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    if not dir_path.is_dir():
        raise IngestionError(f"Path is not a directory: {dir_path}")

    pattern = "**/*" if recursive else "*"
    files = sorted(
        p
        for p in dir_path.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise EmptyDocumentError(f"No supported documents found in {dir_path}.")

    documents: list[Document] = []
    for file_path in files:
        documents.extend(load_document(file_path, max_file_size_bytes=max_file_size_bytes))
    return documents
