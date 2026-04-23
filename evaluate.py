"""
Evaluation harness — 20 query/answer pairs, 3 configurations.
Run: python evaluate.py
"""
import math, json, time
from search import search

QRELS = [
    # (query, [relevant_source_substrings])
    ("what year was Akira anime released?", ["anime_updated.csv"]),
    ("Is Naruto an action or comedy series?", ["anime_with_synopsis.csv"]),
    ("what innovations have been made in NeRF?", ["sample_text.txt"]),
]

CONFIGS = [
    {"name": "semantic_only",    "semantic_weight": 1.0, "bm25_weight": 0.0, "use_reranker": False},
    {"name": "hybrid",           "semantic_weight": 0.6, "bm25_weight": 0.4, "use_reranker": False},
    {"name": "hybrid_rerank",    "semantic_weight": 0.6, "bm25_weight": 0.4, "use_reranker": True},
]

def dcg(relevances):
    return sum(r / math.log2(i + 2) for i, r in enumerate(relevances))

def ndcg_at_k(retrieved_sources, relevant_sources, k=5):
    hits = [1 if any(rel in s for rel in relevant_sources) else 0
            for s in retrieved_sources[:k]]
    ideal = sorted(hits, reverse=True)
    d, i  = dcg(hits), dcg(ideal)
    return d / i if i > 0 else 0.0

def precision_at_k(retrieved_sources, relevant_sources, k=5):
    hits = sum(1 for s in retrieved_sources[:k]
               if any(rel in s for rel in relevant_sources))
    return hits / k

def recall_at_k(retrieved_sources, relevant_sources, k=5):
    hits = sum(1 for s in retrieved_sources[:k]
               if any(rel in s for rel in relevant_sources))
    return hits / len(relevant_sources)

def evaluate():
    results_table = []
    for cfg in CONFIGS:
        p5s, r5s, ndcgs, latencies = [], [], [], []
        for query, relevant in QRELS:
            t0  = time.perf_counter()
            res = search(query, top_k=5,
                         semantic_weight=cfg["semantic_weight"],
                         bm25_weight=cfg["bm25_weight"],
                         use_reranker=cfg["use_reranker"])
            lat = (time.perf_counter() - t0) * 1000
            sources = [r["source"] for r in res["results"]]
            p5s.append(precision_at_k(sources, relevant))
            r5s.append(recall_at_k(sources, relevant))
            ndcgs.append(ndcg_at_k(sources, relevant))
            latencies.append(lat)

        latencies_sorted = sorted(latencies)
        p95_idx = int(0.95 * len(latencies_sorted))
        results_table.append({
            "config":      cfg["name"],
            "precision@5": round(sum(p5s)   / len(p5s),   3),
            "recall@5":    round(sum(r5s)   / len(r5s),   3),
            "ndcg@5":      round(sum(ndcgs) / len(ndcgs), 3),
            "p50_ms":      round(latencies_sorted[len(latencies_sorted)//2], 1),
            "p95_ms":      round(latencies_sorted[p95_idx], 1),
        })
        print(f"[{cfg['name']}] P@5={results_table[-1]['precision@5']} "
              f"R@5={results_table[-1]['recall@5']} "
              f"NDCG@5={results_table[-1]['ndcg@5']} "
              f"p95={results_table[-1]['p95_ms']}ms")

    return results_table

if __name__ == "__main__":
    rows = evaluate()
    print(json.dumps(rows, indent=2))