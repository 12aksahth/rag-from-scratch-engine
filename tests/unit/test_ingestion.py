"""Unit tests for document ingestion loaders and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as DocxDocument

from backend.ingestion import (
    CorruptedDocumentError,
    EmptyDocumentError,
    FileSizeLimitError,
    IngestionError,
    UnsupportedFormatError,
    load_directory,
    load_document,
)


def create_minimal_pdf(path: Path, pages_text: list[str]) -> None:
    """Create a valid multi-page PDF 1.4 file with extractable text."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_nums: list[int] = []
    next_obj = 4
    page_objects: list[bytes] = []

    for text in pages_text:
        page_num = next_obj
        content_num = next_obj + 1
        next_obj += 2
        page_obj_nums.append(page_num)

        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        page_objects.append(
            f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>\nendobj\n".encode(
                "ascii"
            )
        )
        page_objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )

    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.extend(page_objects)

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    body.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(bytes(body))


def test_load_txt_and_markdown(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Hello plain text.", encoding="utf-8")

    md_file = tmp_path / "guide.md"
    md_file.write_text("# Heading\nMarkdown content.", encoding="utf-8")

    txt_docs = load_document(txt_file)
    assert len(txt_docs) == 1
    assert txt_docs[0].text == "Hello plain text."
    assert txt_docs[0].metadata.filename == "notes.txt"
    assert txt_docs[0].metadata.file_type == "txt"

    md_docs = load_document(md_file)
    assert len(md_docs) == 1
    assert "Markdown content." in md_docs[0].text
    assert md_docs[0].metadata.filename == "guide.md"
    assert md_docs[0].metadata.file_type == "markdown"


def test_load_docx_with_paragraphs_and_table(tmp_path: Path) -> None:
    docx_file = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_paragraph("First paragraph.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "ColA"
    table.rows[0].cells[1].text = "ColB"
    doc.save(str(docx_file))

    docs = load_document(docx_file)
    assert len(docs) == 1
    assert "First paragraph." in docs[0].text
    assert "ColA | ColB" in docs[0].text
    assert docs[0].metadata.file_type == "docx"
    assert docs[0].metadata.filename == "sample.docx"


def test_load_pdf_preserves_pages(tmp_path: Path) -> None:
    pdf_file = tmp_path / "multi.pdf"
    create_minimal_pdf(pdf_file, ["Page one content", "Page two content"])

    docs = load_document(pdf_file)
    assert len(docs) == 2
    assert docs[0].metadata.page_number == 1
    assert docs[0].metadata.total_pages == 2
    assert "Page one content" in docs[0].text
    assert docs[1].metadata.page_number == 2
    assert "Page two content" in docs[1].text


def test_ingestion_error_cases(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(FileNotFoundError):
        load_document(missing)

    unsupported = tmp_path / "data.csv"
    unsupported.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        load_document(unsupported)

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(empty_txt)

    ws_txt = tmp_path / "whitespace.txt"
    ws_txt.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(ws_txt)

    oversized = tmp_path / "large.txt"
    oversized.write_text("x" * 200, encoding="utf-8")
    with pytest.raises(FileSizeLimitError):
        load_document(oversized, max_file_size_bytes=50)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a real pdf")
    with pytest.raises(CorruptedDocumentError):
        load_document(corrupt_pdf)

    corrupt_docx = tmp_path / "corrupt.docx"
    corrupt_docx.write_bytes(b"not a zip archive")
    with pytest.raises(CorruptedDocumentError):
        load_document(corrupt_docx)

    bad_utf8 = tmp_path / "binary.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(CorruptedDocumentError):
        load_document(bad_utf8)

    with pytest.raises(IngestionError):
        load_directory(empty_txt)  # file instead of directory

    blank_pdf = tmp_path / "blank.pdf"
    create_minimal_pdf(blank_pdf, ["   "])
    with pytest.raises(EmptyDocumentError):
        load_document(blank_pdf)

    empty_docx = tmp_path / "empty.docx"
    DocxDocument().save(str(empty_docx))
    with pytest.raises(EmptyDocumentError):
        load_document(empty_docx)


def test_load_directory_ignores_unsupported_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("B doc", encoding="utf-8")
    (tmp_path / "a.md").write_text("A doc", encoding="utf-8")
    (tmp_path / "ignore.json").write_text("{}", encoding="utf-8")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "c.txt").write_text("C doc", encoding="utf-8")

    top_only = load_directory(tmp_path, recursive=False)
    assert [d.metadata.filename for d in top_only] == ["a.md", "b.txt"]

    recursive_docs = load_directory(tmp_path, recursive=True)
    assert [d.metadata.filename for d in recursive_docs] == ["a.md", "b.txt", "c.txt"]


def test_load_directory_missing_and_empty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "missing_dir")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(EmptyDocumentError):
        load_directory(empty_dir)
