"""
Tests for api.py endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from api import app

client = TestClient(app)


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_check(self):
        """Test health check endpoint returns OK."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_health_no_auth_required(self):
        """Test health endpoint doesn't require auth."""
        response = client.get("/health")
        assert response.status_code == 200


class TestSearchEndpoint:
    """Tests for /search endpoint."""

    @patch('api.search')
    def test_search_basic(self, mock_search):
        """Test basic search endpoint."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={
            "query": "test query",
            "top_k": 5
        })
        
        assert response.status_code == 200
        data = response.json()
        assert "query" in data
        assert "results" in data
        mock_search.assert_called_once()

    @patch('api.search')
    def test_search_with_custom_weights(self, mock_search):
        """Test search with custom semantic and BM25 weights."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={
            "query": "test",
            "semantic_weight": 0.7,
            "bm25_weight": 0.3
        })
        
        assert response.status_code == 200
        # Verify weights were passed to search function
        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["semantic_weight"] == 0.7
        assert call_kwargs["bm25_weight"] == 0.3

    @patch('api.search')
    def test_search_weight_validation(self, mock_search):
        """Test that weights must sum to 1.0."""
        response = client.post("/search", json={
            "query": "test",
            "semantic_weight": 0.7,
            "bm25_weight": 0.2  # Sum = 0.9, should fail
        })
        
        assert response.status_code == 400
        assert "must sum to 1.0" in response.json()["detail"]

    @patch('api.search')
    def test_search_invalid_weight_sum(self, mock_search):
        """Test weights that don't sum to 1.0 are rejected."""
        response = client.post("/search", json={
            "query": "test",
            "semantic_weight": 0.5,
            "bm25_weight": 0.6  # Sum > 1.0
        })
        
        assert response.status_code == 400

    @patch('api.search')
    def test_search_min_weight_validation(self, mock_search):
        """Test that negative weights are rejected."""
        response = client.post("/search", json={
            "query": "test",
            "semantic_weight": -0.1,
            "bm25_weight": 1.1
        })
        
        # Should fail on Pydantic validation (weights must be >= 0)
        assert response.status_code == 422

    @patch('api.search')
    def test_search_max_weight_validation(self, mock_search):
        """Test that weights > 1.0 are rejected."""
        response = client.post("/search", json={
            "query": "test",
            "semantic_weight": 1.5,
            "bm25_weight": 0.0
        })
        
        # Should fail on Pydantic validation (weights must be <= 1.0)
        assert response.status_code == 422

    @patch('api.search')
    def test_search_top_k_validation(self, mock_search):
        """Test top_k constraints."""
        # Test minimum
        response = client.post("/search", json={
            "query": "test",
            "top_k": 0  # Min is 1
        })
        assert response.status_code == 422
        
        # Test maximum
        response = client.post("/search", json={
            "query": "test",
            "top_k": 100  # Max is 20
        })
        assert response.status_code == 422

    @patch('api.search')
    def test_search_top_k_defaults(self, mock_search):
        """Test top_k default value."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={"query": "test"})
        
        assert response.status_code == 200
        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["top_k"] == 5  # Default value

    @patch('api.search')
    def test_search_with_metadata_filter(self, mock_search):
        """Test search with metadata filter."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={
            "query": "test",
            "metadata_filter": {"file_type": "pdf", "project": "ml"}
        })
        
        assert response.status_code == 200
        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["metadata_filter"] == {"file_type": "pdf", "project": "ml"}

    @patch('api.search')
    def test_search_reranker_flag(self, mock_search):
        """Test use_reranker parameter."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={
            "query": "test",
            "use_reranker": False
        })
        
        assert response.status_code == 200
        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["use_reranker"] is False

    @patch('api.search')
    def test_search_candidate_pool(self, mock_search):
        """Test candidate_pool parameter."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={
            "query": "test",
            "candidate_pool": 100
        })
        
        assert response.status_code == 200
        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["candidate_pool"] == 100

    @patch('api.search')
    def test_search_candidate_pool_constraints(self, mock_search):
        """Test candidate_pool min and max constraints."""
        # Test minimum (10)
        response = client.post("/search", json={
            "query": "test",
            "candidate_pool": 5
        })
        assert response.status_code == 422
        
        # Test maximum (200)
        response = client.post("/search", json={
            "query": "test",
            "candidate_pool": 300
        })
        assert response.status_code == 422

    @patch('api.search')
    def test_search_missing_query(self, mock_search):
        """Test that query parameter is required."""
        response = client.post("/search", json={})
        assert response.status_code == 422

    @patch('api.search')
    def test_search_empty_query(self, mock_search):
        """Test search with empty query string."""
        mock_search.return_value = {
            "query": "",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={"query": ""})
        
        # Should be allowed (validation only checks required field)
        assert response.status_code == 200

    @patch('api.search')
    def test_search_response_structure(self, mock_search):
        """Test that search response has correct structure."""
        mock_search.return_value = {
            "query": "test",
            "results": [
                {
                    "rank": 1,
                    "content": "Result content",
                    "source": "doc.txt",
                    "metadata": {"type": "txt"},
                    "scores": {
                        "semantic": 0.85,
                        "bm25": 0.72,
                        "hybrid": 0.80,
                        "reranker": 0.88
                    }
                }
            ],
            "latency": {
                "embed_ms": 10.5,
                "semantic_ms": 15.2,
                "bm25_ms": 5.1,
                "rerank_ms": 8.3,
                "total_ms": 39.1
            }
        }
        
        response = client.post("/search", json={"query": "test"})
        
        assert response.status_code == 200
        data = response.json()
        assert "query" in data
        assert "results" in data
        assert "latency" in data
        
        if data["results"]:
            result = data["results"][0]
            assert "rank" in result
            assert "content" in result
            assert "source" in result
            assert "metadata" in result
            assert "scores" in result

    @patch('api.search')
    def test_search_multiple_results(self, mock_search):
        """Test search with multiple results."""
        mock_search.return_value = {
            "query": "test",
            "results": [
                {
                    "rank": i,
                    "content": f"Result {i}",
                    "source": f"doc{i}.txt",
                    "metadata": {},
                    "scores": {
                        "semantic": 0.9 - i*0.1,
                        "bm25": 0.8 - i*0.1,
                        "hybrid": 0.85 - i*0.1,
                        "reranker": 0.92 - i*0.1
                    }
                }
                for i in range(1, 6)
            ],
            "latency": {"total_ms": 60.0}
        }
        
        response = client.post("/search", json={
            "query": "test",
            "top_k": 5
        })
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 5
        # Check ranking
        for i, result in enumerate(data["results"]):
            assert result["rank"] == i + 1

    @patch('api.search')
    def test_search_default_reranker(self, mock_search):
        """Test that use_reranker defaults to True."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        response = client.post("/search", json={"query": "test"})
        
        assert response.status_code == 200
        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["use_reranker"] is True

    @patch('api.search')
    def test_search_valid_weight_combination(self, mock_search):
        """Test various valid weight combinations."""
        mock_search.return_value = {
            "query": "test",
            "results": [],
            "latency": {"total_ms": 50.0}
        }
        
        valid_combinations = [
            (0.5, 0.5),
            (0.6, 0.4),
            (0.7, 0.3),
            (1.0, 0.0),
            (0.0, 1.0),
        ]
        
        for sem_weight, bm25_weight in valid_combinations:
            response = client.post("/search", json={
                "query": "test",
                "semantic_weight": sem_weight,
                "bm25_weight": bm25_weight
            })
            assert response.status_code == 200
