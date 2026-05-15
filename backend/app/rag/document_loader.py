from __future__ import annotations

from pathlib import Path


class DocumentLoadError(RuntimeError):
    pass


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}


def load_document_text(path: str, filename: str | None = None) -> str:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    display_name = filename or file_path.name

    if suffix in {".txt", ".md", ".markdown"}:
        return file_path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return _load_pdf(file_path, display_name)
    if suffix == ".docx":
        return _load_docx(file_path, display_name)
    raise DocumentLoadError(f"unsupported document type for {display_name}")


def _load_pdf(path: Path, display_name: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError("PDF parsing requires the pypdf package") from exc

    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # pragma: no cover - depends on parser internals
        raise DocumentLoadError(f"could not parse PDF {display_name}: {exc}") from exc
    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise DocumentLoadError(f"PDF {display_name} did not contain extractable text")
    return text


def _load_docx(path: Path, display_name: str) -> str:
    try:
        import docx
    except ImportError as exc:
        raise DocumentLoadError("DOCX parsing requires the python-docx package") from exc

    try:
        document = docx.Document(str(path))
        paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    except Exception as exc:  # pragma: no cover - depends on parser internals
        raise DocumentLoadError(f"could not parse DOCX {display_name}: {exc}") from exc
    text = "\n".join(paragraph for paragraph in paragraphs if paragraph)
    if not text:
        raise DocumentLoadError(f"DOCX {display_name} did not contain extractable text")
    return text
