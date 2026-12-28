"""Section-aware chunking with metadata.

Reports are split on '## ' headings (semantic units). Sections longer than
`max_chars` are further split with LangChain's RecursiveCharacterTextSplitter.
"""
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

TITLE_RE = re.compile(r"^#\s+(.*?)\s+-\s+Annual Report\s+(\d{4})", re.M)


def parse_report(path: Path, max_chars: int = 600, overlap: int = 60):
    text = Path(path).read_text(encoding="utf-8")
    m = TITLE_RE.search(text)
    if not m:
        raise ValueError(f"Unrecognised report header in {path}")
    company, year = m.group(1), int(m.group(2))
    doc_id = Path(path).stem
    splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=overlap)
    chunks = []
    for block in re.split(r"^##\s+", text, flags=re.M)[1:]:
        heading, _, body = block.partition("\n")
        body = body.strip()
        if not body:
            continue
        parts = splitter.split_text(body) if len(body) > max_chars else [body]
        for i, part in enumerate(parts):
            suffix = "" if len(parts) == 1 else f"::{i}"
            chunks.append({
                "chunk_id": f"{doc_id}::{heading.strip()}{suffix}",
                "text": f"{company} {year} - {heading.strip()}. {part}",
                "company": company,
                "year": year,
                "section": heading.strip(),
                "doc_id": doc_id,
            })
    return chunks


def load_corpus(raw_dir: Path, **kw):
    out = []
    for p in sorted(Path(raw_dir).glob("*.txt")):
        out.extend(parse_report(p, **kw))
    return out
