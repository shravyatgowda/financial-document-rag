"""Write processed chunks to data/processed/chunks.jsonl.  Run: python -m rag.ingest"""
import json
from pathlib import Path

from .chunking import load_corpus

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    chunks = load_corpus(ROOT / "data" / "raw")
    out = ROOT / "data" / "processed" / "chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(chunks)} chunks -> {out}")
