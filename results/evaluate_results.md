```
[semantic_only] P@5=0.333 R@5=1.667 NDCG@5=0.501 p95=5874.6ms
[hybrid] P@5=0.333 R@5=1.667 NDCG@5=0.519 p95=155.5ms
[hybrid_rerank] P@5=0.333 R@5=1.667 NDCG@5=0.469 p95=613.0ms
[
  {
    "config": "semantic_only",
    "precision@5": 0.333,
    "recall@5": 1.667,
    "ndcg@5": 0.501,
    "p50_ms": 87.2,
    "p95_ms": 5874.6
  },
  {
    "config": "hybrid",
    "precision@5": 0.333,
    "recall@5": 1.667,
    "ndcg@5": 0.519,
    "p50_ms": 65.1,
    "p95_ms": 155.5
  },
  {
    "config": "hybrid_rerank",
    "precision@5": 0.333,
    "recall@5": 1.667,
    "ndcg@5": 0.469,
    "p50_ms": 437.2,
    "p95_ms": 613.0
  }
]
```