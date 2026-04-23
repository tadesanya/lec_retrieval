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

load_dotenv()
DB_DSN = os.getenv("PGVECTOR_DSN")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE  = 512      # tokens (approx chars/4)
CHUNK_OVERLAP = 64
EMBED_DIM   = 384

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
def ingest_directory(directory: str, metadata: dict = None):
    model = SentenceTransformer(EMBED_MODEL)
    conn  = get_conn()
    metadata = metadata or {}

    paths = list(Path(directory).rglob("*"))
    paths = [p for p in paths if p.is_file() and p.suffix.lower()
             in {".pdf", ".txt", ".csv", ".md"}]

    skipped = embedded = 0

    for path in tqdm(paths, desc="Ingesting"):
        raw   = path.read_bytes()
        dhash = sha256(raw)

        # ── doc-level dedup ──
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM doc_registry WHERE doc_hash=%s", (dhash,))
            if cur.fetchone():
                skipped += 1
                continue

        text   = extract_text(path)
        chunks = sentence_aware_chunks(text)

        # batch embed only cache-misses at chunk level
        chunk_hashes  = [sha256(c) for c in chunks]
        with conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_hash FROM doc_chunks WHERE chunk_hash = ANY(%s)",
                (chunk_hashes,)
            )
            existing = {r[0] for r in cur.fetchall()}

        new_idx   = [i for i, h in enumerate(chunk_hashes) if h not in existing]
        new_texts = [chunks[i] for i in new_idx]

        if new_texts:
            embeddings = model.encode(new_texts, batch_size=64,
                                      show_progress_bar=False,
                                      normalize_embeddings=True)
        else:
            embeddings = []

        emb_map = {chunk_hashes[new_idx[i]]: embeddings[i]
                   for i in range(len(new_idx))}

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
                """, (dhash, chash, str(path), i, chunk, emb, json.dumps(meta)))

            cur.execute("""
                INSERT INTO doc_registry (doc_hash, source)
                VALUES (%s,%s) ON CONFLICT DO NOTHING
            """, (dhash, str(path)))

        conn.commit()
        embedded += 1

    conn.close()
    print(f"Done — {embedded} new docs embedded, {skipped} unchanged docs skipped.")
