# Test Suite Summary

## Quick Start

Install test dependencies:
```bash
pip install pytest==7.4.3 pytest-asyncio==0.23.2 pytest-mock==3.12.0 httpx==0.25.2
```

Run tests:
```bash
pytest                                    # All tests
pytest tests/test_ingest.py -v           # Only ingest tests
pytest tests/test_api.py -v              # Only API tests
pytest tests/test_search.py -v           # Only search tests
pytest --cov=. --cov-report=html         # With coverage report
```

## Test Structure

```
tests/
├── __init__.py
├── conftest.py              # Shared fixtures (~150 lines)
├── test_ingest.py           # 21 tests (~350 lines)
├── test_search.py           # 16 tests (~300 lines)
├── test_api.py              # 28 tests (~450 lines)
└── README.md                # Detailed documentation
```

## Test Categories

### 1. ingest.py Tests (21 tests)

**TestExtractText (4 tests)**
- `test_extract_text_from_txt_file`: TXT file extraction
- `test_extract_text_from_csv_file`: CSV conversion to pipe-separated
- `test_extract_text_from_pdf`: PDF text extraction with mock
- `test_extract_text_handles_encoding_errors`: Graceful error handling

**TestSentenceAwareChunks (7 tests)**
- `test_chunking_basic`: Basic sentence-aware chunking
- `test_chunking_respects_max_size`: Size limit enforcement
- `test_chunking_filters_short_chunks`: Minimum length filtering
- `test_chunking_with_overlap`: Overlap application
- `test_chunking_empty_text`: Empty input handling
- `test_chunking_single_sentence`: Single sentence handling
- `test_chunking_no_sentence_markers`: Text without punctuation

**TestSHA256 (6 tests)**
- `test_sha256_string_input`: String hashing
- `test_sha256_bytes_input`: Bytes hashing
- `test_sha256_deterministic`: Consistent hashing
- `test_sha256_different_inputs`: Different inputs different hashes
- `test_sha256_unicode`: Unicode character support
- `test_sha256_empty_string`: Empty string handling

**TestChunkingStrategy (3 tests)**
- `test_chunk_size_effect`: Size parameter effects
- `test_chunk_overlap_effect`: Overlap parameter effects
- `test_real_document_chunking`: Realistic document handling

### 2. search.py Tests (16 tests)

**TestBM25Search (6 tests)**
- `test_bm25_search_basic`: Basic BM25 scoring
- `test_bm25_search_normalization`: Score normalization [0,1]
- `test_bm25_search_empty_candidates`: Empty candidate handling
- `test_bm25_search_ranking`: Relevance ranking
- `test_bm25_search_case_insensitive`: Case-insensitive matching
- `test_bm25_search_single_candidate`: Single candidate normalization

**TestSQLLiteral (5 tests)**
- `test_sql_literal_basic`: No quotes needed
- `test_sql_literal_escapes_quotes`: Single quote escaping
- `test_sql_literal_multiple_quotes`: Multiple quote handling
- `test_sql_literal_no_quotes`: Normal string passthrough
- `test_sql_literal_empty_string`: Empty string handling

**TestSemanticSearch (2 tests)**
- `test_semantic_search_basic`: Basic semantic search
- `test_semantic_search_with_filter`: Metadata filtering

**TestMainSearchFunction (3 tests)**
- `test_search_complete_pipeline`: Full search pipeline
- `test_search_without_reranker`: Disabled reranking
- `test_search_empty_results`: No results handling
- `test_search_scoring_components`: Score presence validation

### 3. api.py Tests (28 tests)

**TestHealthEndpoint (2 tests)**
- `test_health_check`: HTTP 200 response
- `test_health_no_auth_required`: No authentication

**TestSearchEndpoint (26 tests)**

*Basic Functionality*
- `test_search_basic`: Basic search request
- `test_search_with_custom_weights`: Custom weight parameters
- `test_search_response_structure`: Response format validation
- `test_search_multiple_results`: Multiple result handling

*Validation Tests*
- `test_search_weight_validation`: Weight sum = 1.0
- `test_search_invalid_weight_sum`: Sum > 1.0 rejection
- `test_search_min_weight_validation`: Negative weights rejected
- `test_search_max_weight_validation`: Weights > 1.0 rejected
- `test_search_top_k_validation`: Min/max constraints
- `test_search_candidate_pool_constraints`: Pool size limits

*Parameter Tests*
- `test_search_top_k_defaults`: Default value 5
- `test_search_reranker_flag`: use_reranker parameter
- `test_search_candidate_pool`: Pool size parameter
- `test_search_with_metadata_filter`: Metadata filtering
- `test_search_default_reranker`: Default reranker=True

*Error Handling*
- `test_search_missing_query`: Required parameter
- `test_search_empty_query`: Empty string handling

*Weight Combinations*
- `test_search_valid_weight_combination`: Multiple valid combos
  - (0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (1.0, 0.0), (0.0, 1.0)

## Fixtures Used

All tests use fixtures from `conftest.py`:

```python
@pytest.fixture
def sample_text()           # Multi-sentence text
def sample_txt_file()       # Temp TXT file
def sample_csv_file()       # Temp CSV file
def mock_db_connection()    # Mocked psycopg2
def mock_embedding()        # 384-dim vector
def sample_chunks()         # Pre-made chunks
def sample_search_results() # Mock search results
def env_with_db()          # Environment variables
```

## Mocking Strategy

- **Database**: psycopg2 connections fully mocked
- **Models**: SentenceTransformer and CrossEncoder mocked
- **Files**: Real temp files for extract tests; mocked for PDF
- **API**: TestClient for endpoint testing

## Coverage

Expected coverage areas:
- **ingest.py**: ~85% (core logic + edge cases)
- **search.py**: ~80% (search pipeline + scoring)
- **api.py**: ~90% (endpoint validation + responses)

## Running Tests CI/CD

```bash
# With coverage XML for CI
pytest \
  --cov=. \
  --cov-report=xml \
  --junitxml=junit.xml \
  -v tests/
```

Output files:
- `junit.xml`: Test results
- `.coverage`: Coverage data
- `coverage.xml`: Coverage report
- `htmlcov/index.html`: HTML coverage

## Notes

✓ All tests are unit-level (no live services required)
✓ No database connection needed (fully mocked)
✓ No external API calls needed
✓ Fast execution (~2-5 seconds total)
✓ Tests validate both happy path and error cases
✓ Comprehensive parameter validation for API
✓ Semantic preservation checks for chunking
