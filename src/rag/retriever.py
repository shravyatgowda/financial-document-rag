"""ChromaDB-backed retriever with optional metadata filtering."""
import re
import time
from pathlib import Path

import chromadb

from .chunking import load_corpus
from .embeddings import TfidfEmbedder

STOP = set("what was the of in for did how much does at a an and is are which by after to its with report annual year".split())
YEAR_RE = re.compile(r"\b(20\d{2})\b")

# Small finance-domain synonym map used for optional query expansion.
SYNONYMS = {
    "capex": "capital expenditure",
    "capital spending": "capital expenditure",
    "biggest": "largest",
    "business line": "segment",
    "profit": "net income",
    "headcount": "employed people employees",
    "number of employees": "employed people",
    "expect": "expects guidance outlook",
    "principal risk": "risk identifies",
    "risk factor": "risk",
    "operating cash": "cash flow from operations",
}


def expand_query(q: str) -> str:
    low = q.lower()
    extra = [v for k, v in SYNONYMS.items() if k in low]
    return q + " " + " ".join(extra) if extra else q


class Retriever:
    def __init__(self, raw_dir: Path):
        self.chunks = load_corpus(raw_dir)
        self.embedder = TfidfEmbedder().fit([c["text"] for c in self.chunks])
        self.companies = sorted({c["company"] for c in self.chunks})
        self.years = sorted({c["year"] for c in self.chunks})
        client = chromadb.EphemeralClient()
        try:
            client.delete_collection("reports")
        except Exception:
            pass
        self.col = client.create_collection("reports", metadata={"hnsw:space": "cosine"})
        self.col.add(
            ids=[c["chunk_id"] for c in self.chunks],
            documents=[c["text"] for c in self.chunks],
            embeddings=self.embedder.encode([c["text"] for c in self.chunks]).tolist(),
            metadatas=[{k: c[k] for k in ("company", "year", "section", "doc_id")} for c in self.chunks],
        )

    def parse_filters(self, question: str):
        q = question.lower()
        company = next((c for c in self.companies if c.lower() in q), None)
        m = YEAR_RE.search(question)
        year = int(m.group(1)) if m and int(m.group(1)) in self.years else None
        return company, year

    def search(self, question: str, top_k: int = 3, use_filter: bool = True, expand: bool = False):
        t0 = time.perf_counter()
        where = None
        if use_filter:
            company, year = self.parse_filters(question)
            conds = []
            if company:
                conds.append({"company": company})
            if year:
                conds.append({"year": year})
            where = conds[0] if len(conds) == 1 else ({"$and": conds} if conds else None)
        emb = self.embedder.encode([expand_query(question) if expand else question]).tolist()
        res = self.col.query(query_embeddings=emb, n_results=top_k, where=where)
        hits = [
            {"chunk_id": cid, "text": doc, "score": round(1 - dist, 4), **meta}
            for cid, doc, dist, meta in zip(res["ids"][0], res["documents"][0], res["distances"][0], res["metadatas"][0])
        ]
        return hits, (time.perf_counter() - t0) * 1000

    @staticmethod
    def extract_answer(question: str, hits):
        """Return the sentence of the top chunk that best overlaps the question."""
        if not hits:
            return ""
        q_tokens = {t for t in re.findall(r"[a-z]+", question.lower()) if t not in STOP}
        sentences = re.split(r"(?<=[.!?])\s+", hits[0]["text"])[1:] or [hits[0]["text"]]  # drop "Company Year - Section." prefix
        return max(sentences, key=lambda s: len(q_tokens & set(re.findall(r"[a-z]+", s.lower()))))
