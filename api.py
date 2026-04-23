from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from search import search

app = FastAPI(title="Scalable RAG API", version="1.0")

class SearchRequest(BaseModel):
    query:            str
    top_k:            int   = Field(5,   ge=1, le=20)
    semantic_weight:  float = Field(0.6, ge=0.0, le=1.0)
    bm25_weight:      float = Field(0.4, ge=0.0, le=1.0)
    use_reranker:     bool  = True
    candidate_pool:   int   = Field(50,  ge=10, le=200)
    metadata_filter:  Optional[dict] = None

@app.post("/search")
async def search_endpoint(req: SearchRequest):
    if abs(req.semantic_weight + req.bm25_weight - 1.0) > 0.01:
        raise HTTPException(400, "semantic_weight + bm25_weight must sum to 1.0")
    return search(
        query=req.query,
        top_k=req.top_k,
        semantic_weight=req.semantic_weight,
        bm25_weight=req.bm25_weight,
        use_reranker=req.use_reranker,
        candidate_pool=req.candidate_pool,
        metadata_filter=req.metadata_filter,
    )

@app.get("/health")
def health(): return {"status": "ok"}