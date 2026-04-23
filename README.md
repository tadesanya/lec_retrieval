# Assignment 1 — Production-Grade Retrieval Platform
Build a retrieval system that actually scales — not just a RAG demo.

### Must have:

- Ingest 1,000+ documents (PDFs, text, CSVs). Incremental — re-running doesn't re-embed unchanged content
- Chunk intelligently (defend your strategy — size, overlap, semantic vs fixed)
- Hybrid search: BM25 + semantic + cross-encoder re-ranking, all composable, tunable weights
- Metadata filtering (source, date, custom tags)
- Search API: POST /search returning top-5 with score breakdown (BM25 vs semantic vs reranker contribution)
- Evaluation framework: ≥20 query/answer pairs, measure precision@5, recall@5, NDCG across 3 configurations (semantic-only / hybrid / hybrid+rerank)
- Latency budget: p95 <500ms on your hardware, documented

### Hard mode signals we'll look for:

- Which chunk size wins and why — show the numbers
- When does BM25 beat semantic? Show the failure modes
- Cold-cache vs warm-cache latency profile
- Cost per 1,000 queries projected


# Running
Create a `.env` file and add the following env variables:
```bash
# PostgreSQL Vector Database
PGVECTOR_DSN=postgresql://lec_user:lec_password@postgres:5432/lec_retrieval

# Redis for Celery Broker
REDIS_URL=redis://redis:6379/0

# For local development (outside Docker):
# PGVECTOR_DSN=postgresql://lec_user:lec_password@localhost:5432/lec_retrieval
# REDIS_URL=redis://localhost:6379/0
```

Run the program by:
```bash 
# Start all services
docker-compose up -d

# Queue documents (non-blocking, returns immediately)
python -c "from ingest import ingest_directory; ingest_directory('./documents')"

# Monitor tasks at http://localhost:5555 (Flower UI)
```


# Results

### Chunking Strategy:
The system uses a sentence-aware, fixed-size chunking approach with the following parameters:
```
512 tokens, 64-token overlap, sentence-boundary aware.
Size: 512 chars, roughly 128 tokens
```

#### Why I chose this strategy
- Conservative relative to the embedding model's capacity (all-MiniLM-L6-v2 handles 256-384 tokens)
- Avoids truncation; ensures full embedding of chunk content
- Strikes balance between context density and computational cost
- Small enough to retrieve focused, query-relevant results; large enough for minimal semantic coherence
- The overlap of 64 chars, maintains minimal context continuity between adjacent chunks and prevents content loss at chunk boundaries
- Avoids mid-sentence cuts — critical for meaning preservation
No semantic model needed — fast and model-agnostic (works with PDFs, CSVs, TXT)
- Pragmatic middle ground: respects linguistic structure without expensive semantic parsing
- Deterministic — reproducible chunking, cacheable via SHA-256 hashing

#### Why not fully semantic or larger overlap?

- Semantic clustering (topic modeling, embeddings-based splitting) adds latency at ingest time
- Larger overlap increases storage, embedding compute, and search latency without proportional benefit for retrieval
- Character-based approximation is reliable across document types (unlike token counts which vary by tokenizer)

#### Trade-offs accepted:

- Overlap doesn't adapt per document (a technical limitation, not fatal)
- May fragment long contextual spans across chunks (mitigated by small overlap)
- No topic-aware splitting (acceptable since vector search handles semantic relevance)

### Search Result Strategy:
```
semantic: 0.7419   (cosine similarity between query & chunk embeddings)
bm25:     0.9468   (keyword overlap score normalized)
hybrid:   0.8238   (0.6 × 0.7419) + (0.4 × 0.9468)
reranker: 1.0000   (cross-encoder said "perfect match", normalized to 1.0)
```

For the query "What is Cowboy Bebop?", all 5 results are genuinely relevant to the query. With reranker scores of 0.83–1.0, these are quite good. The system correctly retrieved both the series overview and the movie: Tengoku no Tobira. 

BM25 is dominating here — scores of 0.94, 0.95, 0.79 vs semantic scores of 0.74, 0.76, 0.72. This makes total sense because "Cowboy Bebop" is a proper noun / exact-match query. This is the kind of scenario where BM25 shines.

The reranker then correctly re-orders ranks 1 and 2 (rank 2 had a higher hybrid score of 0.8373 but rank 1 ended up #1 after reranking at 1.0 vs 0.983).

Best strategy for your use case:

|Query type|Best config|Why|
|----|----|----|
|"What is Cowboy Bebop" (exact name)|hybrid|BM25 already nails it|
|"dark anime about loss and redemption"|semantic|no keyword overlap possible|
|"best anime with Welsh Corgi"|hybrid + rerank|mixed signals, reranker resolves|

For an anime search corpus, I'd recommend:
```
Bump BM25 weight slightly — titles and proper nouns dominate queries
semantic_weight = 0.5
bm25_weight     = 0.5
use_reranker    = True
```

### Search Latency
```
embed_ms:  25,801ms  ← 25 seconds (!!)
semantic_ms:    12ms  ← fine
bm25_ms:         0.9ms ← fine
rerank_ms:      355ms  ← acceptable
total_ms:  26,171ms  ← way over 500ms budget
```
The 25-second embed time is a cold-cache model load, not actual embedding. SentenceTransformer is loading the all-MiniLM-L6-v2 model weights from disk on first call. This can be improved by loading the model once at startup rather than per-request.

i.e.
```
_embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
```


### Projected cost per 1000 queries on cloud infrastructure
From my initial results
```
390ms per query × 1,000 queries = 390 seconds = ~6.5 hours of compute
```

| Hardware | Est. hourly cost | Per 1,000 queries |
|---|---|---|
| AWS EC2 t3.medium (CPU) | $0.0416/hr | **~$0.27** |
| AWS EC2 c6i.xlarge (CPU, faster) | $0.17/hr | **~$1.10** |
| AWS EC2 g4dn.xlarge (GPU) | $0.526/hr | **~$0.09** ← rerank drops to ~50ms |


