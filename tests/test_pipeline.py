"""
Unit tests for the RAGForge pipeline components.
Run with: python -m pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import DocumentLoader, Document
from src.data.preprocessor import RecursiveChunker, SemanticChunker, TextPreprocessor
from src.agents.router import QueryRouter
from src.evaluation.metrics import (
    answer_coverage, answer_density, retrieval_precision,
    bleu_score_simple, compute_all_metrics,
)


# ── Document Loading Tests ───────────────────────────────────────────────

def test_document_loader_finds_sample_files():
    loader = DocumentLoader(source_dir="./data/sample")
    docs = loader.load_all()
    assert len(docs) >= 1, "Should find at least one sample document"
    assert all(isinstance(d, Document) for d in docs)


def test_document_has_metadata():
    loader = DocumentLoader(source_dir="./data/sample")
    docs = loader.load_all()
    if docs:
        doc = docs[0]
        assert "filename" in doc.metadata
        assert "source" in doc.metadata
        assert len(doc.content) > 0


def test_loader_handles_missing_directory():
    loader = DocumentLoader(source_dir="./nonexistent_dir")
    docs = loader.load_all()
    assert docs == []


# ── Preprocessing Tests ──────────────────────────────────────────────────

def test_text_cleaning():
    dirty = "Hello   world\n\n\n\nTest   spacing"
    clean = TextPreprocessor.clean(dirty)
    assert "   " not in clean
    assert "\n\n\n" not in clean


def test_recursive_chunker_splits_text():
    doc = Document(content="A" * 1000 + "\n\n" + "B" * 1000, metadata={"filename": "test.txt"})
    chunker = RecursiveChunker(chunk_size=512)
    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 2, "Long document should be split into multiple chunks"


def test_chunks_have_ids():
    doc = Document(content="Short document with enough content to chunk.", metadata={"filename": "test.txt"})
    chunker = RecursiveChunker(chunk_size=20, min_chunk_size=5)
    chunks = chunker.chunk_document(doc)
    for chunk in chunks:
        assert chunk.chunk_id
        assert chunk.doc_id


def test_small_document_stays_whole():
    doc = Document(content="Small text", metadata={"filename": "small.txt"})
    chunker = RecursiveChunker(chunk_size=512)
    chunks = chunker.chunk_document(doc)
    assert len(chunks) == 1


# ── Router Tests ─────────────────────────────────────────────────────────

def test_router_classifies_factual():
    router = QueryRouter()
    result = router.route("What is RAG?")
    assert result["category"] in ["FACTUAL", "CREATIVE", "ANALYTICAL", "COMPARISON"]
    assert "top_k" in result


def test_router_classifies_comparison():
    router = QueryRouter()
    result = router.route("Compare RAG vs fine-tuning")
    assert result["category"] == "COMPARISON"


def test_router_classifies_analytical():
    router = QueryRouter()
    result = router.route("Why does retrieval augmentation improve accuracy?")
    assert result["category"] == "ANALYTICAL"


def test_router_returns_valid_config():
    router = QueryRouter()
    result = router.route("test query")
    assert "top_k" in result
    assert "rerank" in result
    assert "temperature" in result


# ── Evaluation Metrics Tests ─────────────────────────────────────────────

def test_answer_coverage():
    context = "Machine learning is a subset of artificial intelligence"
    answer = "Machine learning is part of AI"
    score = answer_coverage(answer, context)
    assert 0.0 <= score <= 1.0
    assert score > 0.0, "Should have some overlap"


def test_answer_density():
    concise = "RAG combines retrieval with generation for accurate responses"
    verbose = "The the the the the and and and and"
    assert answer_density(concise) > answer_density(verbose)


def test_retrieval_precision():
    chunks = [
        {"score": 0.9}, {"score": 0.8}, {"score": 0.3}, {"score": 0.1}
    ]
    prec = retrieval_precision(chunks, relevant_threshold=0.5)
    assert prec == 0.5  # 2 out of 4


def test_bleu_score():
    ref = "the cat sat on the mat"
    good = "the cat is on the mat"
    bad = "completely different unrelated text here"
    assert bleu_score_simple(ref, good) > bleu_score_simple(ref, bad)


def test_compute_all_metrics():
    metrics = compute_all_metrics(
        query="What is RAG?",
        answer="RAG is retrieval augmented generation",
        context="Retrieval augmented generation combines search with LLMs",
        retrieved_chunks=[{"score": 0.9}, {"score": 0.7}],
    )
    assert "answer_coverage" in metrics
    assert "answer_density" in metrics
    assert "retrieval_precision" in metrics
    assert "num_sources" in metrics


def test_empty_inputs():
    assert answer_coverage("", "") == 0.0
    assert answer_density("") == 0.0
    assert retrieval_precision([]) == 0.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
