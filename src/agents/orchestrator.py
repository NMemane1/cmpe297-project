"""
Orchestrator: coordinates the multi-agent RAG pipeline end to end.
Routes queries, retrieves context, generates answers, and evaluates quality.
"""
from __future__ import annotations


import time
from datetime import datetime
from typing import Optional


class AgentOrchestrator:
    """
    The main pipeline that ties everything together:
    Router -> Retriever -> Generator -> Evaluator

    Each step is logged for experiment tracking and debugging.
    """

    def __init__(self, router, retriever, generator, evaluator,
                 experiment_tracker=None):
        self.router = router
        self.retriever = retriever
        self.generator = generator
        self.evaluator = evaluator
        self.tracker = experiment_tracker
        self.query_history = []

    def process_query(self, query: str, evaluate: bool = True) -> dict:
        """
        Run the full RAG pipeline for a single query.

        Steps:
        1. Router classifies the query type
        2. Retriever fetches relevant context (params adjusted by router)
        3. Generator produces a grounded answer
        4. Evaluator scores the answer quality (optional)
        """
        start_time = time.time()
        trace = {"query": query, "timestamp": datetime.now().isoformat(), "steps": {}}

        # --- Step 1: Route ---
        route_start = time.time()
        route_result = self.router.route(query)
        trace["steps"]["routing"] = {
            "category": route_result["category"],
            "latency_ms": round((time.time() - route_start) * 1000),
        }

        # adjust retriever settings based on routing
        self.retriever.top_k = route_result.get("top_k", 5)
        self.retriever.rerank = route_result.get("rerank", True)

        # --- Step 2: Retrieve ---
        retrieve_start = time.time()
        retrieval = self.retriever.retrieve_with_context(query)
        trace["steps"]["retrieval"] = {
            "num_chunks": retrieval["num_chunks"],
            "sources": retrieval["sources"],
            "latency_ms": round((time.time() - retrieve_start) * 1000),
        }

        # --- Step 3: Generate ---
        gen_start = time.time()
        generation = self.generator.generate(
            query=query,
            context=retrieval["context"],
            category=route_result["category"],
            sources=retrieval["sources"],
        )
        trace["steps"]["generation"] = {
            "grounded": generation["grounded"],
            "sources_used": generation["sources_used"],
            "latency_ms": round((time.time() - gen_start) * 1000),
        }

        # --- Step 4: Evaluate ---
        evaluation = None
        if evaluate and generation["grounded"]:
            eval_start = time.time()
            evaluation = self.evaluator.evaluate(
                query=query,
                answer=generation["answer"],
                context=retrieval["context"],
            )
            trace["steps"]["evaluation"] = {
                "scores": evaluation["scores"],
                "aggregate": evaluation["aggregate_score"],
                "passed": evaluation["passed"],
                "latency_ms": round((time.time() - eval_start) * 1000),
            }

        total_time = round((time.time() - start_time) * 1000)

        result = {
            "query": query,
            "answer": generation["answer"],
            "category": route_result["category"],
            "sources": generation.get("source_references", []),
            "evaluation": evaluation,
            "total_latency_ms": total_time,
            "trace": trace,
        }

        self.query_history.append(result)

        if self.tracker:
            self.tracker.log_query(result)

        return result

    def batch_process(self, queries: list[str], evaluate: bool = True) -> list[dict]:
        """Process multiple queries and return all results."""
        results = []
        for i, query in enumerate(queries):
            print(f"Processing query {i+1}/{len(queries)}: {query[:60]}...")
            result = self.process_query(query, evaluate=evaluate)
            results.append(result)
        return results

    def get_performance_summary(self) -> dict:
        """Summarize performance across all processed queries."""
        if not self.query_history:
            return {"total_queries": 0}

        latencies = [r["total_latency_ms"] for r in self.query_history]
        categories = {}
        eval_scores = {"faithfulness": [], "relevance": [],
                      "coherence": [], "completeness": []}

        for r in self.query_history:
            cat = r["category"]
            categories[cat] = categories.get(cat, 0) + 1

            if r.get("evaluation") and r["evaluation"].get("scores"):
                for metric, score in r["evaluation"]["scores"].items():
                    if metric in eval_scores:
                        eval_scores[metric].append(score)

        avg_scores = {}
        for metric, scores in eval_scores.items():
            if scores:
                avg_scores[metric] = round(sum(scores) / len(scores), 3)

        return {
            "total_queries": len(self.query_history),
            "avg_latency_ms": round(sum(latencies) / len(latencies)),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "category_distribution": categories,
            "avg_evaluation_scores": avg_scores,
            "pass_rate": sum(
                1 for r in self.query_history
                if r.get("evaluation", {}).get("passed", False)
            ) / len(self.query_history),
        }
