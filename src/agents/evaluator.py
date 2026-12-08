"""
Evaluator Agent: automatically scores the quality of generated answers
across multiple dimensions without requiring human labels.
"""
from __future__ import annotations


import re
import json


FAITHFULNESS_PROMPT = """You are an evaluation judge. Score how faithfully the answer reflects the given context.

Context: {context}

Answer: {answer}

Score the faithfulness from 0.0 to 1.0 where:
- 1.0 = every claim in the answer is directly supported by the context
- 0.5 = some claims are supported, others are inferred or uncertain
- 0.0 = the answer contradicts or fabricates information not in the context

Respond with ONLY a JSON object: {{"score": <float>, "reasoning": "<brief explanation>"}}"""

RELEVANCE_PROMPT = """You are an evaluation judge. Score how relevant the answer is to the question.

Question: {query}

Answer: {answer}

Score the relevance from 0.0 to 1.0 where:
- 1.0 = the answer directly and completely addresses the question
- 0.5 = the answer partially addresses the question
- 0.0 = the answer is completely off-topic

Respond with ONLY a JSON object: {{"score": <float>, "reasoning": "<brief explanation>"}}"""

COHERENCE_PROMPT = """You are an evaluation judge. Score the coherence and readability of this answer.

Answer: {answer}

Score the coherence from 0.0 to 1.0 where:
- 1.0 = well-structured, logical flow, easy to understand
- 0.5 = mostly understandable but some parts are unclear or disorganized
- 0.0 = incoherent, contradictory, or impossible to follow

Respond with ONLY a JSON object: {{"score": <float>, "reasoning": "<brief explanation>"}}"""

COMPLETENESS_PROMPT = """You are an evaluation judge. Given the question and available context, score how completely the answer addresses what was asked.

Question: {query}

Context: {context}

Answer: {answer}

Score the completeness from 0.0 to 1.0 where:
- 1.0 = covers all aspects of the question that the context can support
- 0.5 = addresses the main point but misses secondary aspects
- 0.0 = barely touches on what was asked

Respond with ONLY a JSON object: {{"score": <float>, "reasoning": "<brief explanation>"}}"""


class EvaluatorAgent:
    """
    Runs LLM-as-a-judge evaluation across four quality dimensions.
    Each metric is scored independently to give a nuanced quality picture.
    """

    METRIC_PROMPTS = {
        "faithfulness": FAITHFULNESS_PROMPT,
        "relevance": RELEVANCE_PROMPT,
        "coherence": COHERENCE_PROMPT,
        "completeness": COMPLETENESS_PROMPT,
    }

    def __init__(self, llm_client, metrics: list[str] = None, threshold: float = 0.7):
        self.llm_client = llm_client
        self.metrics = metrics or ["faithfulness", "relevance", "coherence", "completeness"]
        self.threshold = threshold

    def evaluate(self, query: str, answer: str, context: str) -> dict:
        """
        Score an answer across all configured metrics.
        Returns individual scores, an aggregate score, and a pass/fail verdict.
        """
        scores = {}
        reasonings = {}

        for metric in self.metrics:
            if metric not in self.METRIC_PROMPTS:
                continue

            score, reasoning = self._evaluate_metric(metric, query, answer, context)
            scores[metric] = score
            reasonings[metric] = reasoning

        aggregate = sum(scores.values()) / len(scores) if scores else 0.0

        return {
            "scores": scores,
            "reasonings": reasonings,
            "aggregate_score": round(aggregate, 3),
            "passed": aggregate >= self.threshold,
            "threshold": self.threshold,
        }

    def _evaluate_metric(self, metric: str, query: str, answer: str,
                         context: str) -> tuple[float, str]:
        """Score a single evaluation metric."""
        prompt_template = self.METRIC_PROMPTS[metric]
        prompt = prompt_template.format(query=query, answer=answer, context=context)

        try:
            response = self.llm_client.generate(prompt, temperature=0.0)
            result = self._parse_json_response(response)
            score = float(result.get("score", 0.5))
            score = max(0.0, min(1.0, score))
            reasoning = result.get("reasoning", "")
            return score, reasoning

        except Exception as e:
            return 0.5, f"Evaluation error: {str(e)}"

    def _parse_json_response(self, response: str) -> dict:
        """Extract JSON from the LLM response, handling markdown code blocks."""
        response = response.strip()
        if response.startswith("```"):
            response = re.sub(r'^```\w*\n?', '', response)
            response = re.sub(r'\n?```$', '', response)

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            # try to find JSON within the response
            match = re.search(r'\{[^}]+\}', response)
            if match:
                return json.loads(match.group())
            return {"score": 0.5, "reasoning": "Could not parse evaluation response"}
