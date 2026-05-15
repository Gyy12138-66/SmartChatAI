import asyncio

from app.rag.embeddings import HashingEmbeddingClient
from app.rag.retriever import InMemoryVectorStore, Retriever
from app.storage.models import DocumentChunk


def test_retriever_returns_best_scored_chunks_first() -> None:
    asyncio.run(_assert_retriever_returns_best_scored_chunks_first())


async def _assert_retriever_returns_best_scored_chunks_first() -> None:
    embeddings = HashingEmbeddingClient(dimensions=64)
    shipping_vector, billing_vector = await embeddings.embed(
        ["shipping tracking delivery", "invoice payment billing"]
    )
    shipping_chunk = DocumentChunk(
        document_id="doc-a",
        chunk_index=0,
        content="Shipping tracking delivery",
        metadata={"source": "faq"},
        embedding=shipping_vector,
    )
    billing_chunk = DocumentChunk(
        document_id="doc-b",
        chunk_index=0,
        content="Invoice payment billing",
        metadata={"source": "finance"},
        embedding=billing_vector,
    )
    store = InMemoryVectorStore()
    store.upsert([billing_chunk, shipping_chunk])
    retriever = Retriever(embeddings, store)

    results = await retriever.search("where is my shipping tracking", top_k=2)

    assert results[0].chunk.document_id == "doc-a"
    assert results[0].score >= results[1].score


def test_retriever_filters_by_metadata() -> None:
    asyncio.run(_assert_retriever_filters_by_metadata())


async def _assert_retriever_filters_by_metadata() -> None:
    embeddings = HashingEmbeddingClient(dimensions=64)
    vector = (await embeddings.embed(["returns refunds"])).pop()
    store = InMemoryVectorStore()
    store.upsert(
        [
            DocumentChunk("doc-a", 0, "returns refunds", {"locale": "en"}, vector),
            DocumentChunk("doc-b", 0, "returns refunds", {"locale": "fr"}, vector),
        ]
    )
    retriever = Retriever(embeddings, store)

    results = await retriever.search("returns", top_k=5, filters={"locale": "fr"})

    assert [result.chunk.document_id for result in results] == ["doc-b"]
