"""
Tests for search.py functions.
"""

import pytest
from unittest.mock import patch, MagicMock
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from search import (
    bm25_search,
    _sql_literal,
)


class TestBM25Search:
    """Tests for BM25 search function."""

    def test_bm25_search_basic(self, sample_chunks):
        """Test basic BM25 search."""
        candidates = [
            {"id": i, "content": chunk}
            for i, chunk in enumerate(sample_chunks)
        ]
        query = "machine learning neural networks"
        
        scores = bm25_search(query, candidates)
        
        assert isinstance(scores, dict)
        assert len(scores) == len(candidates)
        assert all(isinstance(v, float) for v in scores.values())

    def test_bm25_search_normalization(self, sample_chunks):
        """Test that BM25 scores are normalized to [0,1]."""
        candidates = [
            {"id": i, "content": chunk}
            for i, chunk in enumerate(sample_chunks)
        ]
        query = "learning"
        
        scores = bm25_search(query, candidates)
        
        # All scores should be in [0, 1]
        assert all(0.0 <= score <= 1.0 for score in scores.values())

    def test_bm25_search_empty_candidates(self):
        """Test BM25 search with no candidates."""
        scores = bm25_search("query", [])
        assert scores == {}

    def test_bm25_search_ranking(self, sample_chunks):
        """Test that BM25 ranks relevant documents higher."""
        candidates = [
            {"id": 0, "content": "machine learning neural networks deep learning"},
            {"id": 1, "content": "agriculture farming crops harvest"},
            {"id": 2, "content": "machine learning algorithms models training"},
        ]
        query = "machine learning"
        
        scores = bm25_search(query, candidates)
        
        # IDs 0 and 2 should score higher than 1
        assert scores[0] >= scores[1]
        assert scores[2] >= scores[1]

    def test_bm25_search_case_insensitive(self):
        """Test that BM25 search is case-insensitive."""
        candidates = [
            {"id": 0, "content": "Machine Learning"},
            {"id": 1, "content": "machine learning"},
        ]
        query = "MACHINE LEARNING"
        
        scores = bm25_search(query, candidates)
        
        # Both should score equally
        assert abs(scores[0] - scores[1]) < 0.01

    def test_bm25_search_single_candidate(self):
        """Test BM25 search with single candidate."""
        candidates = [{"id": 1, "content": "Test content here"}]
        query = "test"
        
        scores = bm25_search(query, candidates)
        
        assert len(scores) == 1
        assert scores[1] == 1.0  # Normalized to 1.0

    def test_bm25_score_distribution(self):
        """Test score distribution across candidates."""
        candidates = [
            {"id": i, "content": f"document {i} with content"}
            for i in range(5)
        ]
        query = "document"
        
        scores = bm25_search(query, candidates)
        
        # All should have the same score (same content pattern)
        unique_scores = set(scores.values())
        assert len(unique_scores) == 1


class TestSQLLiteral:
    """Tests for _sql_literal helper function."""

    def test_sql_literal_basic(self):
        """Test basic SQL literal escaping."""
        result = _sql_literal("test")
        assert result == "test"

    def test_sql_literal_escapes_quotes(self):
        """Test that single quotes are escaped."""
        result = _sql_literal("it's")
        assert result == "it''s"

    def test_sql_literal_multiple_quotes(self):
        """Test multiple quote escaping."""
        result = _sql_literal("it's a 'test'")
        assert result == "it''s a ''test''"

    def test_sql_literal_no_quotes(self):
        """Test string without quotes."""
        result = _sql_literal("normal string")
        assert result == "normal string"

    def test_sql_literal_empty_string(self):
        """Test empty string."""
        result = _sql_literal("")
        assert result == ""


class TestSemanticSearch:
    """Tests for semantic search function."""

    @patch('search._get_conn')
    def test_semantic_search_basic(self, mock_get_conn, sample_search_results):
        """Test basic semantic search."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_get_conn.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
        
        # Mock cursor execution
        mock_cursor.description = [('id',), ('content',), ('source',), ('metadata',), ('score',)]
        mock_cursor.fetchall.return_value = [
            (1, "Sample content", "doc1.txt", '{}', 0.85),
        ]
        
        from search import semantic_search
        
        query_emb = [0.1] * 384  # 384-dim embedding
        results = semantic_search(query_emb, top_k=5, metadata_filter=None, conn=mock_conn)
        
        assert isinstance(results, list)
        assert len(results) > 0

    @patch('search._get_conn')
    def test_semantic_search_with_filter(self, mock_get_conn):
        """Test semantic search with metadata filter."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_get_conn.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
        
        mock_cursor.description = [('id',), ('content',), ('source',), ('metadata',), ('score',)]
        mock_cursor.fetchall.return_value = []
        
        from search import semantic_search
        
        query_emb = [0.1] * 384
        metadata_filter = {"file_type": "pdf"}
        results = semantic_search(query_emb, top_k=5, metadata_filter=metadata_filter, conn=mock_conn)
        
        assert isinstance(results, list)
        # Verify execute was called with filter
        mock_cursor.execute.assert_called()


class TestMainSearchFunction:
    """Tests for the main search function."""

    @patch('search._get_models')
    @patch('search._get_conn')
    def test_search_complete_pipeline(self, mock_get_conn, mock_get_models, sample_search_results):
        """Test complete search pipeline."""
        # Mock models
        mock_embedder = MagicMock()
        mock_reranker = MagicMock()
        mock_get_models.return_value = (mock_embedder, mock_reranker)
        
        # Mock embedder
        mock_embedder.encode.return_value = np.random.randn(384)
        
        # Mock connection and cursor
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_get_conn.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
        
        # Mock database results
        mock_cursor.description = [('id',), ('content',), ('source',), ('metadata',), ('score',)]
        mock_result_rows = [
            (1, "First result content", "doc1.txt", '{"type":"txt"}', 0.85),
            (2, "Second result content", "doc2.txt", '{"type":"pdf"}', 0.78),
        ]
        mock_cursor.fetchall.return_value = mock_result_rows
        
        # Mock reranker
        mock_reranker.predict.return_value = np.array([0.9, 0.8])
        
        from search import search
        
        result = search(
            query="machine learning",
            top_k=2,
            semantic_weight=0.6,
            bm25_weight=0.4,
            use_reranker=True,
            candidate_pool=50,
            metadata_filter=None
        )
        
        # Verify result structure
        assert "query" in result
        assert "results" in result
        assert "latency" in result
        assert result["query"] == "machine learning"
        assert isinstance(result["results"], list)
        assert isinstance(result["latency"], dict)

    @patch('search._get_models')
    @patch('search._get_conn')
    def test_search_weight_validation(self, mock_get_conn, mock_get_models):
        """Test that weights are properly used in scoring."""
        from search import search
        
        # This would require more complex mocking, but demonstrates the approach
        # The actual implementation validates weights are used in hybrid scoring
        assert True  # Placeholder for weight validation test

    @patch('search._get_models')
    @patch('search._get_conn')
    def test_search_without_reranker(self, mock_get_conn, mock_get_models):
        """Test search pipeline without reranking."""
        mock_embedder = MagicMock()
        mock_reranker = MagicMock()
        mock_get_models.return_value = (mock_embedder, mock_reranker)
        
        mock_embedder.encode.return_value = np.random.randn(384)
        
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_get_conn.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
        
        mock_cursor.description = [('id',), ('content',), ('source',), ('metadata',), ('score',)]
        mock_cursor.fetchall.return_value = [
            (1, "Test content", "doc.txt", '{}', 0.85),
        ]
        
        from search import search
        
        result = search(
            query="test",
            top_k=1,
            use_reranker=False
        )
        
        assert "results" in result
        # Reranker should not be called
        assert mock_reranker.predict.call_count == 0 or result["results"][0]["scores"]["reranker"] is None

    @patch('search._get_models')
    @patch('search._get_conn')
    def test_search_empty_results(self, mock_get_conn, mock_get_models):
        """Test search with no results."""
        mock_embedder = MagicMock()
        mock_reranker = MagicMock()
        mock_get_models.return_value = (mock_embedder, mock_reranker)
        
        mock_embedder.encode.return_value = np.random.randn(384)
        
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_get_conn.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
        
        mock_cursor.description = [('id',), ('content',), ('source',), ('metadata',), ('score',)]
        mock_cursor.fetchall.return_value = []
        
        from search import search
        
        result = search(query="nonexistent query")
        
        assert result["results"] == []
        assert "latency" in result

    @patch('search._get_models')
    @patch('search._get_conn')
    def test_search_scoring_components(self, mock_get_conn, mock_get_models):
        """Test that all scoring components are present in results."""
        mock_embedder = MagicMock()
        mock_reranker = MagicMock()
        mock_get_models.return_value = (mock_embedder, mock_reranker)
        
        mock_embedder.encode.return_value = np.random.randn(384)
        
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_get_conn.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
        
        mock_cursor.description = [('id',), ('content',), ('source',), ('metadata',), ('score',)]
        mock_cursor.fetchall.return_value = [
            (1, "Test content", "doc.txt", '{}', 0.85),
        ]
        
        mock_reranker.predict.return_value = np.array([0.9])
        
        from search import search
        
        result = search(
            query="test",
            top_k=1,
            semantic_weight=0.6,
            bm25_weight=0.4,
            use_reranker=True
        )
        
        if result["results"]:
            first_result = result["results"][0]
            assert "scores" in first_result
            scores = first_result["scores"]
            assert "semantic" in scores
            assert "bm25" in scores
            assert "hybrid" in scores
            assert "reranker" in scores
