from __future__ import annotations

from pathlib import Path
import re

from app.core.config import Settings
from app.rag.document_loader import DocumentLoadError, load_document_text
from app.rag.embeddings import EmbeddingClient
from app.rag.retriever import InMemoryVectorStore
from app.rag.splitter import TextSplitter
from app.storage.in_memory import InMemoryStore
from app.storage.models import Document, DocumentChunk


class KnowledgeService:
    def __init__(
        self,
        store: InMemoryStore,
        vector_store: InMemoryVectorStore,
        embedding_client: EmbeddingClient,
        settings: Settings,
    ) -> None:
        self.store = store
        self.vector_store = vector_store
        self.embedding_client = embedding_client
        self.settings = settings
        self.splitter = TextSplitter(settings.rag_chunk_size, settings.rag_chunk_overlap)
        Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

    async def ingest_upload(self, filename: str, content_type: str, content: bytes) -> Document:
        safe_name = _safe_filename(filename)
        document = Document(
            filename=safe_name,
            content_type=content_type or "application/octet-stream",
            path="",
        )
        document.path = str(Path(self.settings.upload_dir) / f"{document.id}-{safe_name}")
        self.store.upsert_document(document)
        Path(document.path).write_bytes(content)
        return await self.index_document(document.id)

    async def index_document(self, document_id: str) -> Document:
        document = self.store.get_document(document_id)
        document.status = "indexing"
        document.error = None
        self.store.upsert_document(document)

        try:
            text = load_document_text(document.path, document.filename)
            text_chunks = self.splitter.split(
                text,
                {
                    "filename": document.filename,
                    "content_type": document.content_type,
                },
            )
            if not text_chunks:
                raise DocumentLoadError("document did not contain indexable text")
            embeddings = await self.embedding_client.embed([chunk.content for chunk in text_chunks])
            chunks = [
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=index,
                    content=text_chunk.content,
                    metadata=text_chunk.metadata,
                    embedding=embeddings[index],
                )
                for index, text_chunk in enumerate(text_chunks)
            ]
            self.vector_store.delete_document(document.id)
            self.vector_store.upsert(chunks)
            self.store.replace_chunks(document.id, chunks)
            document.status = "ready"
            document.error = None
            return self.store.upsert_document(document)
        except Exception as exc:
            self.vector_store.delete_document(document.id)
            self.store.replace_chunks(document.id, [])
            document.status = "failed"
            document.error = str(exc)
            return self.store.upsert_document(document)

    async def reindex_document(self, document_id: str) -> Document:
        return await self.index_document(document_id)

    def list_documents(self) -> list[Document]:
        return self.store.list_documents()

    def delete_document(self, document_id: str) -> None:
        document = self.store.get_document(document_id)
        try:
            Path(document.path).unlink(missing_ok=True)
        finally:
            self.vector_store.delete_document(document_id)
            self.store.delete_document(document_id)


def _safe_filename(filename: str) -> str:
    stem = Path(filename).stem or "document"
    suffix = Path(filename).suffix.lower()
    cleaned_stem = re.sub(r"[^a-zA-Z0-9_.-]+", "-", stem).strip(".-") or "document"
    cleaned_suffix = suffix if suffix in {".txt", ".md", ".markdown", ".pdf", ".docx"} else ".txt"
    return f"{cleaned_stem}{cleaned_suffix}"
