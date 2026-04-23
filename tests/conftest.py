"""
Shared fixtures and configuration for test suite.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import csv
import os


@pytest.fixture
def sample_text():
    """Sample text with multiple sentences for chunking tests."""
    return """This is the first sentence. This is the second sentence. 
    This is the third sentence! How about this question? This is another sentence.
    And here's one more. The final sentence goes here."""


@pytest.fixture
def sample_txt_file(sample_text):
    """Create a temporary text file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(sample_text)
        temp_path = f.name
    yield Path(temp_path)
    os.unlink(temp_path)


@pytest.fixture
def sample_csv_file():
    """Create a temporary CSV file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['name', 'value', 'description'])
        writer.writeheader()
        writer.writerow({'name': 'item1', 'value': '100', 'description': 'First item'})
        writer.writerow({'name': 'item2', 'value': '200', 'description': 'Second item'})
        temp_path = f.name
    yield Path(temp_path)
    os.unlink(temp_path)


@pytest.fixture
def mock_db_connection():
    """Mock PostgreSQL connection object."""
    conn = MagicMock()
    cursor = MagicMock()
    conn.cursor.return_value.__enter__ = MagicMock(return_value=cursor)
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
    return conn, cursor


@pytest.fixture
def mock_embedding():
    """Mock embedding vector (384-dim for all-MiniLM-L6-v2)."""
    import numpy as np
    return np.random.randn(384).astype(np.float32)


@pytest.fixture
def sample_chunks():
    """Sample document chunks."""
    return [
        "This is the first chunk containing some content about machine learning.",
        "The second chunk discusses neural networks and deep learning applications.",
        "The third chunk covers natural language processing and embeddings.",
    ]


@pytest.fixture
def sample_search_results():
    """Sample search results from database."""
    return [
        {
            'id': 1,
            'content': 'Information about neural networks and deep learning.',
            'source': 'documents/sample.txt',
            'metadata': {'file_type': 'txt', 'project': 'ml'},
            'score': 0.85
        },
        {
            'id': 2,
            'content': 'Machine learning fundamentals and algorithms.',
            'source': 'documents/ml_guide.pdf',
            'metadata': {'file_type': 'pdf', 'project': 'ml'},
            'score': 0.78
        },
        {
            'id': 3,
            'content': 'Transformer models for NLP tasks.',
            'source': 'documents/transformers.txt',
            'metadata': {'file_type': 'txt', 'project': 'nlp'},
            'score': 0.72
        },
    ]


@pytest.fixture
def env_with_db(monkeypatch):
    """Set required environment variables for database tests."""
    monkeypatch.setenv("PGVECTOR_DSN", "postgresql://test:test@localhost:5432/test_db")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
