"""Evaluate retrieval on data/qa_pairs.csv.  Run: python -m rag.evaluate

Metrics: recall@1, recall@3 (gold chunk retrieved), answer hit rate (gold value
present in the extracted answer sentence) and per-query latency.
"""
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .retriever import Retriever

CFG = ""
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output"


def run(retriever, rows, use_filter, expand=False):
    per_q, lat = [], []
    for r in rows:
        hits, ms = retriever.search(r["question"], top_k=3, use_filter=use_filter, expand=expand)
        ids = [h["chunk_id"] for h in hits]
        ans = retriever.extract_answer(r["question"], hits)
        per_q.append({
            "qid": r["qid"], "config": CFG, "filter": use_filter, "question": r["question"],
            "gold_chunk_id": r["gold_chunk_id"], "top1": ids[0] if ids else "",
            "hit_at_1": bool(ids and ids[0] == r["gold_chunk_id"]),
            "hit_at_3": r["gold_chunk_id"] in ids,
            "answer_has_gold_value": r["gold_value"] in ans,
            "latency_ms": round(ms, 2),
        })
        lat.append(ms)
    n = len(per_q)
    lat_sorted = sorted(lat)
    summary = {
        "n_questions": n,
        "recall_at_1": round(sum(p["hit_at_1"] for p in per_q) / n, 4),
        "recall_at_3": round(sum(p["hit_at_3"] for p in per_q) / n, 4),
        "answer_hit_rate": round(sum(p["answer_has_gold_value"] for p in per_q) / n, 4),
        "latency_ms_mean": round(statistics.mean(lat), 2),
        "latency_ms_p50": round(statistics.median(lat), 2),
        "latency_ms_p95": round(lat_sorted[int(0.95 * (n - 1))], 2),
    }
    return summary, per_q


def main():
    rows = list(csv.DictReader(open(ROOT / "data" / "qa_pairs.csv", encoding="utf-8")))
    retriever = Retriever(ROOT / "data" / "raw")
    retriever.search("warm up", 1)
    results, all_q = {}, []
    global CFG
    for name, flt, exp in (("baseline_no_filter", False, False), ("metadata_filter", True, False),
                           ("metadata_filter_plus_query_expansion", True, True)):
        CFG = name
        s, pq = run(retriever, rows, flt, exp)
        results[name] = s
        all_q += pq
    results["corpus"] = {"documents": len(list((ROOT / "data" / "raw").glob("*.txt"))), "chunks": len(retriever.chunks),
                         "note": "Synthetic reports; TF-IDF embeddings; extractive answers."}
    OUT.mkdir(exist_ok=True)
    (OUT / "eval_results.json").write_text(json.dumps(results, indent=2))
    with open(OUT / "eval_per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_q[0]))
        w.writeheader(); w.writerows(all_q)
    samples = []
    for r in rows[:5]:
        hits, ms = retriever.search(r["question"], 3, True, True)
        samples.append({"question": r["question"], "answer": retriever.extract_answer(r["question"], hits),
                        "top_source": hits[0]["chunk_id"], "gold": r["gold_value"], "latency_ms": round(ms, 2)})
    (OUT / "sample_responses.json").write_text(json.dumps(samples, indent=2))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = ["Recall@1", "Recall@3", "Answer hit"]
    x = range(len(labels))
    for i, (k, col) in enumerate((("baseline_no_filter", "#cbd5e0"), ("metadata_filter", "#90cdf4"), ("metadata_filter_plus_query_expansion", "#2b6cb0"))):
        vals = [results[k]["recall_at_1"], results[k]["recall_at_3"], results[k]["answer_hit_rate"]]
        ax.bar([p + i * 0.27 for p in x], vals, width=0.27, label=k.replace("_", " "), color=col)
    ax.set_xticks([p + 0.27 for p in x]); ax.set_xticklabels(labels); ax.set_ylim(0, 1.05)
    ax.set_title("Retrieval quality on 80 synthetic Q&A pairs"); ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "retrieval_metrics.png", dpi=150)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
