from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .schema import Document


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def load_documents(paths: Iterable[str | Path], errors: list[str] | None = None) -> list[Document]:
    documents: list[Document] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            _record_error(errors, f"{path.name}: file was not found.")
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            _record_error(errors, f"{path.name}: unsupported file type.")
            continue
        try:
            loaded_documents = _load_single_document(path)
        except ValueError as exc:
            _record_error(errors, f"{path.name}: {exc}")
            continue
        documents.extend(loaded_documents)
    return documents


def _record_error(errors: list[str] | None, message: str) -> None:
    if errors is not None:
        errors.append(message)


def _load_single_document(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return [Document(text=path.read_text(encoding="utf-8", errors="ignore"), source=path.name)]
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    return []


def _load_pdf(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError, PdfStreamError
    except ImportError as exc:
        raise RuntimeError("Install pypdf to ingest PDF files: pip install pypdf") from exc

    try:
        reader = PdfReader(str(path), strict=False)
    except (PdfReadError, PdfStreamError, EOFError, OSError) as exc:
        raise ValueError(
            "PDF appears to be corrupted, truncated, encrypted, or partially downloaded."
        ) from exc

    if reader.is_encrypted:
        raise ValueError("encrypted PDFs are not supported yet.")

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except (PdfReadError, PdfStreamError, EOFError, OSError):
            continue
        if text.strip():
            documents.append(Document(text=text, source=path.name, page=page_number))

    if not documents:
        raise ValueError("no readable text could be extracted from this PDF.")
    return documents


def _load_docx(path: Path) -> list[Document]:
    try:
        import docx
    except ImportError as exc:
        raise RuntimeError("Install python-docx to ingest DOCX files: pip install python-docx") from exc

    document = docx.Document(str(path))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    return [Document(text=text, source=path.name)]
