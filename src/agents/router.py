"""
Query Router Agent: classifies incoming queries to determine the best
retrieval strategy and processing path.
"""
from __future__ import annotations


import re
from typing import Optional


ROUTER_PROMPT = """You are a query classification agent. Classify the user's query into exactly one category.

Categories:
- FACTUAL: straightforward questions looking for specific facts or definitions
- ANALYTICAL: questions requiring comparison, analysis, or reasoning across multiple sources
- CREATIVE: requests for summaries, explanations, or rephrasing of content
- COMPARISON: questions that explicitly compare two or more concepts or approaches

Respond with ONLY the category name in uppercase, nothing else.

Query: {query}
Category:"""


class QueryRouter:
    """
    Routes queries to the appropriate processing strategy based on
    query type classification. Uses an LLM for nuanced classification
    with a rule-based fallback.
    """

    CATEGORY_CONFIG = {
        "FACTUAL": {"top_k": 3, "rerank": True, "temperature": 0.1},
        "ANALYTICAL": {"top_k": 7, "rerank": True, "temperature": 0.3},
        "CREATIVE": {"top_k": 5, "rerank": False, "temperature": 0.5},
        "COMPARISON": {"top_k": 8, "rerank": True, "temperature": 0.2},
    }

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def route(self, query: str) -> dict:
        """
        Classify a query and return the routing config.
        Returns dict with category name and retrieval parameters.
        """
        category = self._classify(query)
        config = self.CATEGORY_CONFIG.get(category, self.CATEGORY_CONFIG["FACTUAL"])

        return {
            "category": category,
            "query": query,
            **config,
        }

    def _classify(self, query: str) -> str:
        """Try LLM classification first, fall back to rules."""
        if self.llm_client:
            try:
                return self._llm_classify(query)
            except Exception:
                pass
        return self._rule_classify(query)

    def _llm_classify(self, query: str) -> str:
        prompt = ROUTER_PROMPT.format(query=query)
        response = self.llm_client.generate(prompt, temperature=0.0)
        category = response.strip().upper()

        if category in self.CATEGORY_CONFIG:
            return category
        return self._rule_classify(query)

    def _rule_classify(self, query: str) -> str:
        """Simple keyword-based classification as a fallback."""
        q = query.lower()

        comparison_words = ["compare", "versus", "vs", "difference between",
                           "better", "worse", "pros and cons", "advantages"]
        if any(w in q for w in comparison_words):
            return "COMPARISON"

        analytical_words = ["why", "how does", "explain why", "analyze",
                           "implications", "impact", "relationship between"]
        if any(w in q for w in analytical_words):
            return "ANALYTICAL"

        creative_words = ["summarize", "explain", "describe", "write",
                         "rephrase", "simplify", "overview"]
        if any(w in q for w in creative_words):
            return "CREATIVE"

        return "FACTUAL"
