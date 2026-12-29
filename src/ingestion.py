"""Multi-format document ingestion (PDF, DOCX, TXT) with AR/EN page-aware chunking."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import BinaryIO

from docx import Document as DocxDocument
from pydantic import BaseModel, Field
from pypdf import PdfReader

from src.config import MAX_UPLOAD_FILES, SUPPORTED_EXTENSIONS

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
PAGE_MARKER_RE = re.compile(r"^\s*---\s*(?:Page|صفحة)\s+(\d+)\s*---\s*$", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u061F\u061B])\s+")


class DocumentChunk(BaseModel):
    """A single indexed text chunk with source document and page metadata."""

    chunk_id: str
    source: str
    page: int = Field(ge=1)
    text: str
    char_count: int = Field(ge=1)
    language: str = Field(default="en")


class FileIngestionStats(BaseModel):
    """Per-file summary produced during ingestion."""

    filename: str
    pages: int
    chunks: int
    language: str
    status: str = "ok"
    error: str | None = None


class IngestionReport(BaseModel):
    """Aggregate summary of an ingestion run."""

    files_processed: int
    total_pages: int
    total_chunks: int
    languages: list[str]
    file_stats: list[FileIngestionStats]
    warnings: list[str] = Field(default_factory=list)


def detect_language(text: str) -> str:
    """Detect whether text is primarily Arabic, English, or mixed."""
    ar_count = len(ARABIC_CHAR_RE.findall(text))
    en_count = len(LATIN_CHAR_RE.findall(text))
    total = ar_count + en_count
    if total == 0:
        return "unknown"
    ar_ratio = ar_count / total
    if ar_ratio >= 0.65:
        return "ar"
    if ar_ratio <= 0.15:
        return "en"
    return "mixed"


def clean_text(text: str) -> str:
    """Normalize line breaks and excessive spaces while preserving paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def extract_pages_from_pdf(data: bytes) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, text) pairs from PDF bytes."""
    reader = PdfReader(io.BytesIO(data))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = clean_text(raw)
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def extract_pages_from_docx(data: bytes, chars_per_page_fallback: int = 2400) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, text) pairs from DOCX bytes.

    Respects explicit Word page breaks (<w:br w:type="page"/>) and tables.
    Falls back to character-budget pagination when no manual breaks exist.
    """
    doc = DocxDocument(io.BytesIO(data))
    pages_buffer: list[list[str]] = [[]]
    has_explicit_breaks = False

    # Walk body elements in document order (paragraphs + tables)
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        tag = child.tag
        if tag == qn("w:p"):
            para = Paragraph(child, doc)
            text = para.text.strip()
            # Check for explicit page breaks inside paragraph runs
            xml_str = child.xml
            if 'w:type="page"' in xml_str or "w:lastRenderedPageBreak" in xml_str:
                has_explicit_breaks = True
                if pages_buffer[-1]:
                    pages_buffer.append([])
            if text:
                pages_buffer[-1].append(text)
        elif tag == qn("w:tbl"):
            table = Table(child, doc)
            rows_text: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows_text.append(" | ".join(cells))
            if rows_text:
                pages_buffer[-1].append("\n".join(rows_text))

    if has_explicit_breaks:
        pages: list[tuple[int, str]] = []
        for idx, blocks in enumerate(pages_buffer, start=1):
            joined = clean_text("\n\n".join(blocks))
            if joined:
                pages.append((idx, joined))
        return pages

    # Fallback pagination by character budget when no page breaks exist
    all_blocks = pages_buffer[0]
    pages = []
    current_blocks: list[str] = []
    current_len = 0
    page_num = 1
    for block in all_blocks:
        if current_blocks and current_len + len(block) > chars_per_page_fallback:
            pages.append((page_num, clean_text("\n\n".join(current_blocks))))
            page_num += 1
            current_blocks = [block]
            current_len = len(block)
        else:
            current_blocks.append(block)
            current_len += len(block) + 2
    if current_blocks:
        pages.append((page_num, clean_text("\n\n".join(current_blocks))))
    return pages


def extract_pages_from_txt(data: bytes) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, text) pairs from UTF-8/UTF-16/CP1256 TXT bytes."""
    decoded = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
        try:
            decoded = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    lines = decoded.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    pages: list[tuple[int, str]] = []
    current_page = 1
    buffer: list[str] = []

    for line in lines:
        marker = PAGE_MARKER_RE.match(line)
        if marker:
            if buffer:
                text = clean_text("\n".join(buffer))
                if text:
                    pages.append((current_page, text))
                buffer = []
            current_page = int(marker.group(1))
        else:
            buffer.append(line)

    if buffer:
        text = clean_text("\n".join(buffer))
        if text:
            pages.append((current_page, text))

    return pages


def split_text_into_chunks(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split a single page's text into overlapping semantic chunks respecting AR/EN boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []

    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sentences:
                if len(sent) <= chunk_size:
                    units.append(sent)
                else:
                    # Hard wrap overly long single sentences by words
                    words = sent.split()
                    current = ""
                    for word in words:
                        candidate = f"{current} {word}".strip() if current else word
                        if len(candidate) <= chunk_size:
                            current = candidate
                        else:
                            if current:
                                units.append(current)
                            current = word
                    if current:
                        units.append(current)

    chunks: list[str] = []
    current_chunk = ""

    for unit in units:
        separator = "\n\n" if current_chunk else ""
        candidate = f"{current_chunk}{separator}{unit}"
        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            if chunk_overlap > 0 and current_chunk:
                tail = current_chunk[-chunk_overlap:].strip()
                # Avoid starting overlap mid-word
                if " " in tail:
                    tail = tail.split(" ", 1)[1].strip()
                current_chunk = f"{tail}\n{unit}".strip() if tail else unit
                if len(current_chunk) > chunk_size:
                    current_chunk = unit
            else:
                current_chunk = unit

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def _make_chunk_id(source: str, page: int, idx: int, text: str) -> str:
    digest = hashlib.md5(f"{source}:{page}:{idx}:{text[:80]}".encode("utf-8")).hexdigest()[:8]
    return f"c_{page}_{idx}_{digest}"


def ingest_bytes(
    filename: str,
    data: bytes,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> tuple[list[DocumentChunk], FileIngestionStats]:
    """Ingest a single file's bytes into page-attributed DocumentChunk objects."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return [], FileIngestionStats(
            filename=filename,
            pages=0,
            chunks=0,
            language="unknown",
            status="error",
            error=f"Unsupported file format '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    try:
        if ext == ".pdf":
            pages = extract_pages_from_pdf(data)
        elif ext == ".docx":
            pages = extract_pages_from_docx(data)
        else:
            pages = extract_pages_from_txt(data)
    except Exception as exc:
        return [], FileIngestionStats(
            filename=filename,
            pages=0,
            chunks=0,
            language="unknown",
            status="error",
            error=f"Failed to parse {filename}: {exc}",
        )

    if not pages:
        return [], FileIngestionStats(
            filename=filename,
            pages=0,
            chunks=0,
            language="unknown",
            status="error",
            error=f"No readable text found in {filename}.",
        )

    chunks: list[DocumentChunk] = []
    combined_sample = "\n".join(text for _, text in pages[:3])
    file_lang = detect_language(combined_sample)

    for page_num, page_text in pages:
        parts = split_text_into_chunks(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, part in enumerate(parts, start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=_make_chunk_id(filename, page_num, idx, part),
                    source=filename,
                    page=page_num,
                    text=part,
                    char_count=len(part),
                    language=detect_language(part),
                )
            )

    stats = FileIngestionStats(
        filename=filename,
        pages=len(pages),
        chunks=len(chunks),
        language=file_lang,
        status="ok",
    )
    return chunks, stats


def ingest_files(
    files: list[tuple[str, bytes]],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    max_files: int = MAX_UPLOAD_FILES,
) -> tuple[list[DocumentChunk], IngestionReport]:
    """Ingest up to max_files (filename, bytes) pairs and return all chunks + report."""
    warnings: list[str] = []
    if len(files) > max_files:
        warnings.append(
            f"Received {len(files)} files; only the first {max_files} files were processed."
        )
        files = files[:max_files]

    all_chunks: list[DocumentChunk] = []
    file_stats: list[FileIngestionStats] = []
    languages_found: set[str] = set()

    for filename, data in files:
        chunks, stats = ingest_bytes(
            filename=filename,
            data=data,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        file_stats.append(stats)
        if stats.status == "ok":
            all_chunks.extend(chunks)
            if stats.language != "unknown":
                languages_found.add(stats.language)
        elif stats.error:
            warnings.append(stats.error)

    report = IngestionReport(
        files_processed=sum(1 for s in file_stats if s.status == "ok"),
        total_pages=sum(s.pages for s in file_stats),
        total_chunks=len(all_chunks),
        languages=sorted(languages_found),
        file_stats=file_stats,
        warnings=warnings,
    )
    return all_chunks, report


def ingest_directory(
    directory: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> tuple[list[DocumentChunk], IngestionReport]:
    """Load and ingest all supported documents in a local directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    file_pairs: list[tuple[str, bytes]] = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            file_pairs.append((path.name, path.read_bytes()))

    return ingest_files(file_pairs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def read_uploaded_files(uploaded_files: list[BinaryIO]) -> list[tuple[str, bytes]]:
    """Convert Streamlit UploadedFile objects into (filename, bytes) tuples."""
    pairs: list[tuple[str, bytes]] = []
    for f in uploaded_files:
        name = getattr(f, "name", "document.txt")
        data = f.getvalue() if hasattr(f, "getvalue") else f.read()
        pairs.append((name, data))
    return pairs
