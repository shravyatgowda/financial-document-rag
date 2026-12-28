"""FastAPI service.  Run:  uvicorn rag.api:app --port 8000  (PYTHONPATH=src)"""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .retriever import Retriever

RAW_DIR = Path(os.getenv("RAW_DIR", Path(__file__).resolve().parents[2] / "data" / "raw"))
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = Retriever(RAW_DIR)
    yield
    state.clear()


app = FastAPI(title="Financial Document RAG API", version="1.0.0", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(3, ge=1, le=10)
    use_metadata_filter: bool = True
    expand_query: bool = True


@app.get("/health")
def health():
    r = state["retriever"]
    return {"status": "ok", "chunks": len(r.chunks), "companies": len(r.companies)}


@app.post("/query")
def query(q: Query):
    t0 = time.perf_counter()
    r = state["retriever"]
    hits, _ = r.search(q.question, q.top_k, q.use_metadata_filter, q.expand_query)
    return {
        "answer": r.extract_answer(q.question, hits),
        "sources": [{k: h[k] for k in ("chunk_id", "company", "year", "section", "score")} for h in hits],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
