from pathlib import Path

from rag.chunking import load_corpus

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_corpus_loads_with_metadata():
    chunks = load_corpus(RAW)
    assert len(chunks) == 128
    assert {"company", "year", "section", "chunk_id"} <= set(chunks[0])


def test_chunk_ids_unique():
    ids = [c["chunk_id"] for c in load_corpus(RAW)]
    assert len(ids) == len(set(ids))
