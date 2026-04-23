# Celery Async Ingest Setup

This document explains the asynchronous document ingest pipeline using Celery, Redis, and PostgreSQL.

## Architecture

The system uses three main components:

- **PostgreSQL + pgvector**: Stores document chunks and embeddings
- **Redis**: Message broker for Celery task queue
- **Celery Worker**: Processes document embedding tasks asynchronously
- **Flower** (optional): Web UI for monitoring Celery tasks

## Quick Start with Docker Compose

### 1. Prerequisites

- Docker & Docker Compose installed
- Python 3.10+ (if running locally outside containers)

### 2. Start Services

```bash
docker-compose up -d
```

This starts:
- PostgreSQL on `localhost:5432`
- Redis on `localhost:6379`
- Celery worker (processing tasks)
- Flower monitoring UI on `http://localhost:5555`

### 3. Initialize Database

```bash
docker-compose exec celery_worker python -c "from ingest import init_db; init_db()"
```

Or run from your local Python:

```bash
python -c "from ingest import init_db; init_db()"
```

### 4. Queue Documents for Ingestion

```python
from ingest import ingest_directory

# Queue all documents in a directory
task_ids = ingest_directory("./documents", metadata={"project": "my_project"})

# Returns immediately with task IDs
# print(task_ids)  # ['abc123', 'def456', ...]
```

### 5. Monitor Progress

- **Flower UI**: http://localhost:5555
- **Check specific task**:

```python
from ingest import celery_app

result = celery_app.AsyncResult('task-id-here')
print(result.state)    # PENDING, STARTED, SUCCESS, FAILURE
print(result.result)   # Task result or error
```

## Local Development (Without Docker)

If you want to run Celery locally:

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Update .env

```bash
# Use local PostgreSQL/Redis instead of Docker hostnames
PGVECTOR_DSN=postgresql://lec_user:lec_password@localhost:5432/lec_retrieval
REDIS_URL=redis://localhost:6379/0
```

### 3. Start Celery Worker

```bash
celery -A ingest worker --loglevel=info
```

### 4. Queue Tasks from Python

```python
from ingest import ingest_directory
task_ids = ingest_directory("./documents")
```

## API Integration

Add task queuing to FastAPI:

```python
from fastapi import FastAPI
from ingest import ingest_directory

app = FastAPI()

@app.post("/ingest")
def queue_ingest(directory: str):
    task_ids = ingest_directory(directory)
    return {"queued": len(task_ids), "task_ids": task_ids}

@app.get("/task/{task_id}")
def get_task_status(task_id: str):
    from ingest import celery_app
    result = celery_app.AsyncResult(task_id)
    return {
        "task_id": task_id,
        "state": result.state,
        "result": result.result if result.ready() else None
    }
```

## Task Configuration

Key settings in `ingest.py`:

```python
celery_app.conf.update(
    broker_url=REDIS_URL,           # Redis broker
    result_backend=REDIS_URL,       # Store results in Redis
    task_serializer='json',         # Use JSON for serialization
    task_track_started=True,        # Track task start events
)
```

## Troubleshooting

### Worker not processing tasks

1. Check worker is running: `docker-compose logs celery_worker`
2. Verify Redis connection: `redis-cli ping` → should return `PONG`
3. Check Flower UI for errors: http://localhost:5555

### PostgreSQL connection errors

```bash
docker-compose exec postgres psql -U lec_user -d lec_retrieval -c "SELECT 1"
```

### Reset everything

```bash
docker-compose down -v  # Remove all volumes
docker-compose up -d    # Start fresh
```

## Performance Tuning

### Worker Concurrency

Adjust in docker-compose.yml:

```yaml
celery_worker:
  command: celery -A ingest worker --loglevel=info --concurrency=8
```

Higher concurrency = more parallel tasks (set to CPU count + 2)

### Batch Embedding

In `process_document()` task:

```python
embeddings = model.encode(new_texts, batch_size=128,  # Increase batch size
                          show_progress_bar=False,
                          normalize_embeddings=True)
```

## Monitoring Metrics

Via Flower (`http://localhost:5555`):

- Task state distribution (SUCCESS, FAILURE, PENDING)
- Worker status and uptime
- Task execution time histograms
- Queue depth
- Worker memory usage

## Cleanup

Stop all services:

```bash
docker-compose down
```

Remove persistent data:

```bash
docker-compose down -v
```
