from app.rag.splitter import TextSplitter


def test_splitter_drops_empty_chunks_and_preserves_metadata() -> None:
    splitter = TextSplitter(chunk_size=80, overlap=10)
    chunks = splitter.split(
        "\n\nShipping policy\n\nOrders ship within two days. Tracking is emailed.\n\nReturns allowed.",
        {"filename": "faq.md"},
    )

    assert chunks
    assert all(chunk.content.strip() for chunk in chunks)
    assert chunks[0].metadata["filename"] == "faq.md"
    assert chunks[0].metadata["chunk_index"] == 0
    assert "start_offset" in chunks[0].metadata
    assert "end_offset" in chunks[0].metadata


def test_splitter_rejects_invalid_overlap() -> None:
    try:
        TextSplitter(chunk_size=100, overlap=100)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("expected invalid overlap to raise")
