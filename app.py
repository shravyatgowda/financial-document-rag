"""Live API: BGE retrieval with a metadata filter, then a Gemini answer."""
import json, logging, os, re, sys, time, urllib.request
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastembed import TextEmbedding
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from rag.chunking import load_corpus

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
MODEL = TextEmbedding("BAAI/bge-small-en-v1.5", threads=1)
CHUNKS = load_corpus(ROOT / "data" / "raw")

def embed(texts):
    v = np.array(list(MODEL.embed(texts, batch_size=16)))
    return v / np.linalg.norm(v, axis=1, keepdims=True)

VECTORS = embed([c["text"] for c in CHUNKS])
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
RULES = ("Answer only from the context, in one sentence, copying values exactly as written. "
         "If the context does not contain the answer, reply NOT_FOUND.")

def retrieve(question, k=3):
    q = question.lower()
    company = next((c["company"] for c in CHUNKS if c["company"].lower() in q), None)
    m = re.search(r"\b(20\d{2})\b", question)
    year = int(m.group(1)) if m and int(m.group(1)) in {c["year"] for c in CHUNKS} else None
    keep = [i for i, c in enumerate(CHUNKS)
            if (not company or c["company"] == company) and (not year or c["year"] == year)]
    scores = VECTORS[keep] @ embed([question])[0]
    return [CHUNKS[keep[i]] for i in np.argsort(-scores)[:k]]

def generate(prompt):
    body = json.dumps({"systemInstruction": {"parts": [{"text": RULES}]},
                       "contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json",
                                             "x-goog-api-key": os.environ["GEMINI_KEY"]})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]).strip()

app = FastAPI(title="Financial document Q&A (synthetic reports)")
recent = []

class Question(BaseModel):
    question: str = Field(max_length=300, examples=["What was the revenue of Dunmore Energy in 2024?"])

@app.get("/")
def home():
    return RedirectResponse("/docs")

@app.post("/ask")
def ask(body: Question):
    now = time.time()
    recent[:] = [t for t in recent if now - t < 60]
    if len(recent) >= 10:
        raise HTTPException(429, "Too many requests, try again in a minute")
    recent.append(now)
    hits = retrieve(body.question)
    context = "\n".join(h["text"] for h in hits)
    try:
        answer = generate(f"Context:\n{context}\n\nQuestion: {body.question}")
    except Exception:
        logging.exception("generation failed")
        raise HTTPException(502, "Answer service unavailable")
    logging.info("question_chars=%d ms=%.0f", len(body.question), (time.time() - now) * 1000)
    return {"answer": answer, "sources": [h["chunk_id"] for h in hits]}
