import os, time, json
import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL   = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DB_DSN         = os.environ["PGVECTOR_DSN"]

_embedder  = None
_reranker  = None

def _get_models():
    global _embedder, _reranker
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
        _reranker = CrossEncoder(RERANK_MODEL)
    return _embedder, _reranker

def _get_conn():
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    return conn

# candidate retrieval 
def semantic_search(query_emb: list[float], top_k: int,
                    metadata_filter: dict, conn) -> list[dict]:
    where, params = [], []
    for key, val in (metadata_filter or {}).items():
        where.append(f"metadata->>{_sql_literal(key)} = %s")
        params.append(str(val))

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    params += [query_emb, top_k]

    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT id, content, source, metadata,
                   1 - (embedding <=> %s::vector) AS score
            FROM doc_chunks
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, params[:-2] + [query_emb, query_emb, top_k])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

def bm25_search(query: str, candidates: list[dict]) -> dict[int, float]:
    """
    Run BM25 over the candidate set (already narrowed by semantic search).
    Returns {id: bm25_score} normalised to [0,1].
    """
    if not candidates:
        return {}
    corpus = [c["content"].lower().split() for c in candidates]
    bm25   = BM25Okapi(corpus)
    scores = bm25.get_scores(query.lower().split())
    max_s  = max(scores) if max(scores) > 0 else 1.0
    return {candidates[i]["id"]: float(scores[i] / max_s)
            for i in range(len(candidates))}

def _sql_literal(s: str) -> str:
    return s.replace("'", "''")

# main search function 
def search(
    query: str,
    top_k: int = 5,
    semantic_weight: float = 0.6,  # α
    bm25_weight: float = 0.4,      # 1-α
    use_reranker: bool = True,
    candidate_pool: int = 50,      # over-fetch before re-rank
    metadata_filter: dict = None,
) -> dict:
    t0 = time.perf_counter()
    embedder, reranker = _get_models()
    conn = _get_conn()

    # 1. embed query
    query_emb = embedder.encode(query, normalize_embeddings=True).tolist()
    t_embed = time.perf_counter()

    # 2. semantic candidates
    candidates = semantic_search(query_emb, candidate_pool, metadata_filter, conn)
    t_semantic = time.perf_counter()

    # 3. BM25 scores over the same candidates
    bm25_scores = bm25_search(query, candidates)
    t_bm25 = time.perf_counter()

    # 4. hybrid fusion
    for c in candidates:
        sem  = float(c["score"])                      # cosine sim [0,1]
        bm25 = bm25_scores.get(c["id"], 0.0)
        c["semantic_score"] = round(sem, 4)
        c["bm25_score"]     = round(bm25, 4)
        c["hybrid_score"]   = round(
            semantic_weight * sem + bm25_weight * bm25, 4)

    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    top_candidates = candidates[:top_k * 3]   # trim before re-rank

    # 5. cross-encoder re-ranking
    reranker_scores_map = {}
    if use_reranker and top_candidates:
        pairs  = [(query, c["content"]) for c in top_candidates]
        scores = reranker.predict(pairs)
        # normalize to [0,1]
        min_s, max_s = min(scores), max(scores)
        rng = max_s - min_s or 1.0
        for c, raw in zip(top_candidates, scores):
            norm = float((raw - min_s) / rng)
            c["reranker_score"] = round(norm, 4)
            reranker_scores_map[c["id"]] = norm
        top_candidates.sort(key=lambda x: x["reranker_score"], reverse=True)
    else:
        for c in top_candidates:
            c["reranker_score"] = None

    t_rerank = time.perf_counter()
    conn.close()

    results = top_candidates[:top_k]
    latency_ms = round((t_rerank - t0) * 1000, 1)

    return {
        "query": query,
        "results": [
            {
                "rank": i + 1,
                "content": r["content"][:500],
                "source": r["source"],
                "metadata": r["metadata"],
                "scores": {
                    "semantic": r["semantic_score"],
                    "bm25": r["bm25_score"],
                    "hybrid": r["hybrid_score"],
                    "reranker": r["reranker_score"],
                },
            }
            for i, r in enumerate(results)
        ],
        "latency": {
            "embed_ms":    round((t_embed    - t0) * 1000, 1),
            "semantic_ms": round((t_semantic - t_embed) * 1000, 1),
            "bm25_ms":     round((t_bm25    - t_semantic) * 1000, 1),
            "rerank_ms":   round((t_rerank  - t_bm25) * 1000, 1),
            "total_ms":    latency_ms,
        },
        "config": {
            "semantic_weight": semantic_weight,
            "bm25_weight": bm25_weight,
            "use_reranker": use_reranker,
        },
    }