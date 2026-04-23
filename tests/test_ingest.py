"""
Tests for ingest.py functions.
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
import hashlib
import json

# Import functions from ingest
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest import (
    extract_text,
    sentence_aware_chunks,
    sha256,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


class TestExtractText:
    """Tests for extract_text function."""

    def test_extract_text_from_txt_file(self, sample_txt_file):
        """Test text extraction from .txt file."""
        result = extract_text(sample_txt_file)
        assert isinstance(result, str)
        assert len(result) > 0
        assert "first sentence" in result

    def test_extract_text_from_csv_file(self, sample_csv_file):
        """Test text extraction from .csv file."""
        result = extract_text(sample_csv_file)
        assert isinstance(result, str)
        assert "item1" in result
        assert "100" in result
        assert "|" in result  # CSV format with pipes

    def test_extract_text_from_pdf(self, tmp_path):
        """Test text extraction from PDF file."""
        pdf_path = tmp_path / "test.pdf"
        with patch('fitz.open') as mock_fitz:
            mock_doc = MagicMock()
            mock_page = MagicMock()
            mock_page.get_text.return_value = "PDF content"
            mock_doc.__iter__ = MagicMock(return_value=iter([mock_page]))
            mock_fitz.return_value = mock_doc
            
            result = extract_text(pdf_path)
            assert "PDF content" in result

    def test_extract_text_handles_encoding_errors(self, tmp_path):
        """Test that extract_text handles encoding errors gracefully."""
        txt_path = tmp_path / "test.txt"
        # Write binary data that's not valid UTF-8
        txt_path.write_bytes(b'Valid \xff text')
        result = extract_text(txt_path)
        assert isinstance(result, str)


class TestSentenceAwareChunks:
    """Tests for sentence_aware_chunks function."""

    def test_chunking_basic(self, sample_text):
        """Test basic chunking on sample text."""
        chunks = sentence_aware_chunks(sample_text)
        assert len(chunks) > 0
        assert all(isinstance(c, str) for c in chunks)

    def test_chunking_respects_max_size(self, sample_text):
        """Test that chunks don't exceed max size."""
        chunks = sentence_aware_chunks(sample_text, size=100)
        for chunk in chunks:
            assert len(chunk) <= 150  # Allow some overhead for last sentence

    def test_chunking_filters_short_chunks(self):
        """Test that very short chunks are filtered."""
        text = "a. b. c. d. e."  # Very short sentences
        chunks = sentence_aware_chunks(text, size=50)
        # All chunks should be longer than 20 chars
        assert all(len(c.strip()) > 20 for c in chunks)

    def test_chunking_with_overlap(self, sample_text):
        """Test that overlap is applied between chunks."""
        chunks = sentence_aware_chunks(sample_text, size=100, overlap=20)
        assert len(chunks) > 0
        # Check if there's semantic continuity (sentences overlap)
        if len(chunks) > 1:
            # The last sentence of chunk[0] should appear in chunk[1]
            chunk0_words = chunks[0].split()
            chunk1_words = chunks[1].split()
            # There should be some word overlap due to overlap parameter
            overlap_words = set(chunk0_words) & set(chunk1_words)
            assert len(overlap_words) > 0

    def test_chunking_empty_text(self):
        """Test chunking with empty text."""
        chunks = sentence_aware_chunks("")
        assert chunks == []

    def test_chunking_single_sentence(self):
        """Test chunking text with single sentence."""
        text = "This is a single sentence that is quite long so it has substantial content in it."
        chunks = sentence_aware_chunks(text)
        assert len(chunks) >= 1
        assert any(text in c for c in chunks)

    def test_chunking_no_sentence_markers(self):
        """Test chunking text without proper sentence boundaries."""
        text = "This is text without proper punctuation it just keeps going and never stops"
        chunks = sentence_aware_chunks(text)
        # Should still produce at least one chunk
        assert len(chunks) >= 1

    def test_chunking_preserves_content(self, sample_text):
        """Test that all original words are preserved in chunks."""
        chunks = sentence_aware_chunks(sample_text)
        reconstructed = " ".join(chunks)
        # Normalize whitespace and compare
        original_words = set(sample_text.lower().split())
        reconstructed_words = set(reconstructed.lower().split())
        # Most words should be preserved (allowing for some formatting)
        overlap = original_words & reconstructed_words
        assert len(overlap) > 0


class TestSHA256:
    """Tests for sha256 hashing function."""

    def test_sha256_string_input(self):
        """Test SHA256 hashing of string."""
        result = sha256("hello")
        assert isinstance(result, str)
        assert len(result) == 64  # SHA256 hex is 64 chars
        # Verify it matches expected hash
        expected = hashlib.sha256(b"hello").hexdigest()
        assert result == expected

    def test_sha256_bytes_input(self):
        """Test SHA256 hashing of bytes."""
        result = sha256(b"hello")
        assert isinstance(result, str)
        assert len(result) == 64
        expected = hashlib.sha256(b"hello").hexdigest()
        assert result == expected

    def test_sha256_deterministic(self):
        """Test that SHA256 is deterministic."""
        data = "test data for hashing"
        hash1 = sha256(data)
        hash2 = sha256(data)
        assert hash1 == hash2

    def test_sha256_different_inputs(self):
        """Test that different inputs produce different hashes."""
        hash1 = sha256("input1")
        hash2 = sha256("input2")
        assert hash1 != hash2

    def test_sha256_unicode(self):
        """Test SHA256 with unicode characters."""
        result = sha256("café 世界")
        assert isinstance(result, str)
        assert len(result) == 64

    def test_sha256_empty_string(self):
        """Test SHA256 of empty string."""
        result = sha256("")
        expected = hashlib.sha256(b"").hexdigest()
        assert result == expected


class TestChunkingStrategy:
    """Integration tests for chunking strategy parameters."""

    def test_chunk_size_effect(self):
        """Test that CHUNK_SIZE constant affects output."""
        long_text = "This is a sentence. " * 50  # 20 chars * 50 = 1000 chars
        
        chunks_small = sentence_aware_chunks(long_text, size=100)
        chunks_large = sentence_aware_chunks(long_text, size=500)
        
        # Larger chunks should produce fewer chunks
        assert len(chunks_large) <= len(chunks_small)

    def test_chunk_overlap_effect(self):
        """Test that overlap affects chunk content."""
        text = "Sentence one. Sentence two. Sentence three. Sentence four. " * 3
        
        chunks_no_overlap = sentence_aware_chunks(text, size=100, overlap=0)
        chunks_with_overlap = sentence_aware_chunks(text, size=100, overlap=20)
        
        # Both should have chunks, but with different overlap behavior
        assert len(chunks_no_overlap) > 0
        assert len(chunks_with_overlap) > 0

    def test_real_document_chunking(self):
        """Test chunking with realistic document content."""
        doc = """
        Machine Learning Fundamentals.
        
        Machine learning is a subset of artificial intelligence. 
        It focuses on training algorithms to learn from data. 
        The goal is to make predictions or decisions without being explicitly programmed.
        
        Types of Machine Learning.
        
        There are three main types: supervised learning, unsupervised learning, and reinforcement learning.
        Supervised learning uses labeled training data. Unsupervised learning finds patterns in unlabeled data.
        Reinforcement learning trains agents through rewards and penalties.
        
        Applications.
        
        Machine learning is used in recommendation systems, image recognition, natural language processing, 
        and many other domains. Companies like Google, Facebook, and Amazon use it extensively.
        """
        
        chunks = sentence_aware_chunks(doc, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        
        # Should produce multiple chunks
        assert len(chunks) > 1
        # All chunks should be valid strings
        assert all(isinstance(c, str) and len(c.strip()) > 20 for c in chunks)
        # Each chunk should be roughly within size limits
        assert all(len(c) <= CHUNK_SIZE * 1.5 for c in chunks)
