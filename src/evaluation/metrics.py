"""
Retrieval and generation quality metrics computed without an LLM.
These complement the LLM-as-judge scores from the evaluator agent.
"""
from __future__ import annotations


import re
import math
from collections import Counter
from typing import Optional


def cosine_similarity(vec_a, vec_b) -> float:
    """Compute cosine similarity between two vectors."""
    import numpy as np
    dot = np.dot(vec_a, vec_b)
    norm = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    return float(dot / norm) if norm > 0 else 0.0


def retrieval_precision(retrieved_chunks: list[dict], relevant_threshold: float = 0.5) -> float:
    """
    What fraction of retrieved chunks are actually relevant?
    Uses the similarity score as a proxy for relevance.
    """
    if not retrieved_chunks:
        return 0.0
    relevant = sum(1 for c in retrieved_chunks if c.get("score", 0) >= relevant_threshold)
    return relevant / len(retrieved_chunks)


def retrieval_recall_estimate(retrieved_chunks: list[dict], total_relevant: int = None) -> float:
    """
    Estimate recall based on score distribution.
    Without ground truth labels, we use the gap between best and worst
    retrieved scores as a heuristic — a large gap suggests we're capturing
    the full range, a small gap at high scores suggests there's more.
    """
    if not retrieved_chunks or len(retrieved_chunks) < 2:
        return 1.0 if retrieved_chunks else 0.0

    scores = sorted([c.get("score", 0) for c in retrieved_chunks], reverse=True)
    score_range = scores[0] - scores[-1]

    if total_relevant:
        return min(1.0, len(retrieved_chunks) / total_relevant)

    # heuristic: if the worst retrieved chunk still scores high,
    # there might be more relevant docs we missed
    if scores[-1] > 0.7:
        return 0.7
    elif score_range > 0.3:
        return 0.9
    else:
        return 0.8


def answer_coverage(answer: str, context: str) -> float:
    """
    What fraction of key terms in the context appear in the answer?
    Measures whether the answer actually uses the retrieved information.
    """
    if not answer or not context:
        return 0.0

    context_words = set(_extract_key_terms(context))
    answer_words = set(_extract_key_terms(answer))

    if not context_words:
        return 0.0

    overlap = context_words & answer_words
    return len(overlap) / len(context_words)


def answer_density(answer: str) -> float:
    """
    Ratio of unique content words to total words.
    High density = concise and information-rich. Low = repetitive or verbose.
    """
    words = answer.lower().split()
    if not words:
        return 0.0

    stop_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
                  "being", "have", "has", "had", "do", "does", "did", "will",
                  "would", "could", "should", "may", "might", "can", "shall",
                  "to", "of", "in", "for", "on", "with", "at", "by", "from",
                  "it", "this", "that", "these", "those", "and", "or", "but",
                  "not", "no", "as", "if", "then", "than", "so"}

    content_words = [w for w in words if w not in stop_words and len(w) > 2]
    if not content_words:
        return 0.0

    unique = set(content_words)
    return len(unique) / len(content_words)


def bleu_score_simple(reference: str, candidate: str, n: int = 2) -> float:
    """
    Simplified BLEU score for comparing generated text to reference.
    Uses up to n-gram overlap without brevity penalty smoothing.
    """
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()

    if not cand_tokens or not ref_tokens:
        return 0.0

    scores = []
    for gram_size in range(1, n + 1):
        ref_ngrams = Counter(_get_ngrams(ref_tokens, gram_size))
        cand_ngrams = Counter(_get_ngrams(cand_tokens, gram_size))

        overlap = sum((cand_ngrams & ref_ngrams).values())
        total = sum(cand_ngrams.values())

        if total == 0:
            scores.append(0.0)
        else:
            scores.append(overlap / total)

    if any(s == 0 for s in scores):
        return 0.0

    log_avg = sum(math.log(s) for s in scores) / len(scores)
    brevity = min(1.0, len(cand_tokens) / len(ref_tokens))

    return brevity * math.exp(log_avg)


def compute_all_metrics(query: str, answer: str, context: str,
                        retrieved_chunks: list[dict] = None) -> dict:
    """Compute all available metrics for a single query-answer pair."""
    metrics = {
        "answer_coverage": round(answer_coverage(answer, context), 3),
        "answer_density": round(answer_density(answer), 3),
        "answer_length": len(answer.split()),
    }

    if retrieved_chunks:
        metrics["retrieval_precision"] = round(
            retrieval_precision(retrieved_chunks), 3
        )
        metrics["retrieval_recall_est"] = round(
            retrieval_recall_estimate(retrieved_chunks), 3
        )
        metrics["num_sources"] = len(retrieved_chunks)
        metrics["avg_relevance_score"] = round(
            sum(c.get("score", 0) for c in retrieved_chunks) / len(retrieved_chunks), 3
        )

    return metrics


def _extract_key_terms(text: str) -> list[str]:
    """Pull out meaningful words, filtering stopwords and short tokens."""
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    stop_words = {"the", "and", "for", "are", "but", "not", "you", "all",
                  "can", "has", "her", "was", "one", "our", "out", "this",
                  "that", "with", "from", "have", "been", "some", "them",
                  "than", "its", "over", "also", "into", "just", "about",
                  "would", "could", "should", "which", "their", "there",
                  "these", "those", "being", "between", "each", "other"}
    return [w for w in words if w not in stop_words]


def _get_ngrams(tokens: list[str], n: int) -> list[tuple]:
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
