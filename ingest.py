import hashlib, json, os, re, time
from pathlib import Path
from typing import Generator
import fitz  
from dotenv import load_dotenv
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from tqdm import tqdm
import numpy as np
from celery import Celery

load_dotenv()
DB_DSN = os.getenv("PGVECTOR_DSN")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE  = 512      # tokens (approx chars/4)
CHUNK_OVERLAP = 64
EMBED_DIM   = 384

# Celery app configuration
celery_app = Celery(__name__)
celery_app.conf.update(
    broker_url=REDIS_URL,
    result_backend=REDIS_URL,
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
)

# schema definition with vector extension and appropriate indexes for efficient retrieval
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS doc_chunks (
    id          SERIAL PRIMARY KEY,
    doc_hash    VARCHAR(64) NOT NULL,   -- SHA-256 of raw file bytes
    chunk_hash  VARCHAR(64) UNIQUE NOT NULL,  -- SHA-256 of chunk text
    source      TEXT NOT NULL,
    chunk_index INT  NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(384),
    metadata    JSONB DEFAULT '{}',
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS doc_registry (
    doc_hash    VARCHAR(64) PRIMARY KEY,
    source      TEXT NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON doc_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_hash ON doc_chunks (doc_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_metadata  ON doc_chunks USING gin (metadata);
"""

def get_conn():
    conn = psycopg2.connect(DB_DSN)
    register_vector(conn)
    return conn

def init_db():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
        conn.commit()

# text extraction
def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        doc = fitz.open(str(path))
        return "\n".join(p.get_text() for p in doc)
    elif suffix == ".csv":
        import csv
        rows = []
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                rows.append(" | ".join(f"{k}: {v}" for k, v in row.items()))
        return "\n".join(rows)
    else:  # .txt, .md, anything else
        return path.read_text(encoding="utf-8", errors="replace")

# chunking
def sentence_aware_chunks(text: str, size: int = CHUNK_SIZE,
                          overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split on sentence boundaries, accumulate until `size` chars, then step
    back `overlap` chars. Pure-character approach — model-agnostic, fast.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, buf, buf_len = [], [], 0

    for sent in sentences:
        slen = len(sent)
        if buf_len + slen > size and buf:
            chunk_text = " ".join(buf)
            chunks.append(chunk_text)
            # roll back overlap worth of sentences
            rollback, rb_len = [], 0
            for s in reversed(buf):
                rb_len += len(s)
                rollback.insert(0, s)
                if rb_len >= overlap:
                    break
            buf, buf_len = rollback, rb_len
        buf.append(sent)
        buf_len += slen

    if buf:
        chunks.append(" ".join(buf))
    return [c for c in chunks if len(c.strip()) > 20]

# hashing
def sha256(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()

# incremental ingest
@celery_app.task(bind=True, name='ingest.process_document')
def process_document(self, file_path: str, metadata: dict = None):
    """
    Celery task: process a single document asynchronously.
    Extracts text, creates chunks, embeds, and stores in DB.
    """
    try:
        metadata = metadata or {}
        path = Path(file_path)
        
        # Extract text
        text = extract_text(path)
        chunks = sentence_aware_chunks(text)
        
        if not chunks:
            return {"status": "skipped", "path": file_path, "reason": "no chunks"}
        
        # Initialize embedding model in worker
        model = SentenceTransformer(EMBED_MODEL)
        
        # Hash chunks
        chunk_hashes = [sha256(c) for c in chunks]
        
        # Check for existing chunks
        conn = get_conn()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_hash FROM doc_chunks WHERE chunk_hash = ANY(%s)",
                (chunk_hashes,)
            )
            existing = {r[0] for r in cur.fetchall()}
        
        new_idx = [i for i, h in enumerate(chunk_hashes) if h not in existing]
        new_texts = [chunks[i] for i in new_idx]
        
        # Embed only new chunks
        if new_texts:
            embeddings = model.encode(new_texts, batch_size=64,
                                      show_progress_bar=False,
                                      normalize_embeddings=True)
        else:
            embeddings = []
        
        emb_map = {chunk_hashes[new_idx[i]]: embeddings[i]
                   for i in range(len(new_idx))}
        
        # Store in database
        doc_hash = sha256(path.read_bytes())
        
        with conn.cursor() as cur:
            for i, (chunk, chash) in enumerate(zip(chunks, chunk_hashes)):
                if chash in existing:
                    continue
                emb = emb_map[chash].tolist()
                meta = {**metadata, "source": str(path),
                        "file_type": path.suffix.lstrip(".")}
                cur.execute("""
                    INSERT INTO doc_chunks
                        (doc_hash, chunk_hash, source, chunk_index, content, embedding, metadata)
                    VALUES (%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (chunk_hash) DO NOTHING
                """, (doc_hash, chash, str(path), i, chunk, emb, json.dumps(meta)))
            
            cur.execute("""
                INSERT INTO doc_registry (doc_hash, source)
                VALUES (%s,%s) ON CONFLICT DO NOTHING
            """, (doc_hash, str(path)))
        
        conn.commit()
        conn.close()
        
        return {
            "status": "success",
            "path": file_path,
            "chunks": len(chunks),
            "new_chunks": len(new_idx)
        }
    
    except Exception as exc:
        conn.close()
        raise self.retry(exc=exc, countdown=5, max_retries=3)


def ingest_directory(directory: str, metadata: dict = None):
    """
    Queue documents for asynchronous processing via Celery.
    Returns immediately after queuing all tasks.
    """
    metadata = metadata or {}
    
    paths = list(Path(directory).rglob("*"))
    paths = [p for p in paths if p.is_file() and p.suffix.lower()
             in {".pdf", ".txt", ".csv", ".md"}]
    
    conn = get_conn()
    queued = skipped = 0
    task_ids = []
    
    for path in paths:
        raw = path.read_bytes()
        dhash = sha256(raw)
        
        # ── doc-level dedup ──
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM doc_registry WHERE doc_hash=%s", (dhash,))
            if cur.fetchone():
                skipped += 1
                continue
        
        # Queue task instead of processing synchronously
        task = process_document.delay(str(path), metadata)
        task_ids.append(task.id)
        queued += 1
    
    conn.close()
    
    print(f"Queued {queued} documents for processing ({skipped} unchanged docs skipped).")
    print(f"Task IDs: {task_ids[:5]}{'...' if len(task_ids) > 5 else ''}")
    return task_ids
