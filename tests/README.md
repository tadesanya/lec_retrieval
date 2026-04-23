# Test Suite Documentation

## Overview

Comprehensive test suite for the RAG retrieval system covering:
- **ingest.py**: Text extraction, chunking, hashing
- **search.py**: BM25, semantic search, hybrid scoring, reranking
- **api.py**: FastAPI endpoints and validation

## Test Coverage

### ingest.py Tests (21 tests)
- **Text Extraction**: TXT, CSV, PDF, encoding error handling
- **Chunking**: Basic chunking, size limits, overlap, filtering, preservation
- **Hashing**: SHA256 determinism, unicode, edge cases
- **Strategy**: Size and overlap effects, realistic documents

### search.py Tests (16 tests)
- **BM25**: Normalization, ranking, case-insensitivity
- **SQL Literal**: Quote escaping
- **Semantic Search**: Basic search, metadata filtering
- **Main Search**: Complete pipeline, weights, reranking, empty results
- **Scoring**: Component presence and correctness

### api.py Tests (28 tests)
- **Health Endpoint**: Basic checks
- **Search Endpoint**: Validation, weights, constraints
- **Parameters**: All SearchRequest fields
- **Error Handling**: Invalid inputs, constraint violations
- **Response Format**: Structure and content

## Running Tests

### Run All Tests
```bash
pytest
```

### Run Specific Test File
```bash
pytest tests/test_ingest.py
pytest tests/test_search.py
pytest tests/test_api.py
```

### Run Specific Test Class
```bash
pytest tests/test_ingest.py::TestSentenceAwareChunks
pytest tests/test_api.py::TestSearchEndpoint
```

### Run Specific Test
```bash
pytest tests/test_ingest.py::TestSentenceAwareChunks::test_chunking_basic
```

### Run with Verbose Output
```bash
pytest -v
```

### Run with Coverage Report
```bash
pytest --cov=. --cov-report=html
```

### Run Only Fast Tests
```bash
pytest tests/test_ingest.py tests/test_api.py -v
```

## Test Organization

```
tests/
├── __init__.py
├── conftest.py          # Shared fixtures and configuration
├── test_ingest.py       # Tests for ingest.py functions
├── test_search.py       # Tests for search.py functions
└── test_api.py          # Tests for api.py endpoints
```

## Key Fixtures (conftest.py)

- `sample_text`: Multi-sentence sample text
- `sample_txt_file`: Temporary text file
- `sample_csv_file`: Temporary CSV file
- `mock_db_connection`: Mocked PostgreSQL connection
- `sample_chunks`: Pre-made document chunks
- `sample_search_results`: Mock search results
- `env_with_db`: Environment variables for DB tests

## Mocking Strategy

- **Database calls**: All DB operations are mocked to avoid external dependencies
- **Models**: SentenceTransformer and CrossEncoder are mocked
- **File I/O**: Temporary files used for real file tests; mocked for PDF/errors
- **API**: TestClient used for endpoint testing

## Example Test Execution

```bash
# Install test dependencies
pip install pytest pytest-asyncio pytest-mock httpx

# Run all tests with coverage
pytest --cov=. --cov-report=term-missing

# Run tests in parallel (if pytest-xdist installed)
pytest -n auto

# Run with markers
pytest -m "not slow"
```

## Common Issues

### Import Errors
- Ensure the project root is in PYTHONPATH
- Tests add parent directory to sys.path automatically

### Database Connection Errors
- Tests mock all DB connections (no live DB required)
- If running integration tests, set environment variables in .env

### Model Loading
- SentenceTransformer models are mocked in tests
- First real run will download ~100MB of model data

## Continuous Integration

For CI/CD pipelines, run:

```bash
pytest \
  --cov=. \
  --cov-report=xml \
  --junitxml=junit.xml \
  -v
```

This generates:
- `junit.xml`: Test results for CI systems
- Coverage XML for integration with coverage services

## Notes

- All tests are unit tests (no live services required)
- Tests use mocking extensively to avoid external dependencies
- API tests validate both request validation and response format
- Chunking tests verify semantic preservation and overlap
- Search tests cover scoring, normalization, and ranking
