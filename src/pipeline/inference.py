"""
Inference pipeline: sets up all agents and runs the full query flow.
Can be used standalone from the command line or imported by the Streamlit app.
"""
from __future__ import annotations


import sys
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.embeddings import EmbeddingModel
from src.retrieval.vector_store import VectorStore
from src.retrieval.retriever import Retriever
from src.agents.llm_client import LLMClient
from src.agents.router import QueryRouter
from src.agents.generator import GeneratorAgent
from src.agents.evaluator import EvaluatorAgent
from src.agents.orchestrator import AgentOrchestrator
from src.evaluation.experiment import ExperimentTracker


def build_pipeline(config_path: str = "./config/config.yaml") -> AgentOrchestrator:
    """
    Wire up all components and return a ready-to-use orchestrator.
    This is the single entry point that the Streamlit app and CLI both use.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Embedding model (same one used during ingestion)
    embed_model = EmbeddingModel(
        model_name=config["embeddings"]["model"],
        batch_size=config["embeddings"]["batch_size"],
    )

    # Vector store
    store = VectorStore(
        collection_name=config["vector_store"]["collection_name"],
        persist_dir=config["vector_store"]["persist_directory"],
    )

    # Retriever
    retriever = Retriever(
        vector_store=store,
        embedding_model=embed_model,
        top_k=config["retrieval"]["top_k"],
        score_threshold=config["retrieval"]["score_threshold"],
        rerank=config["retrieval"]["rerank"],
        rerank_top_k=config["retrieval"]["rerank_top_k"],
    )

    # LLM client
    llm = LLMClient(
        provider=config["llm"]["provider"],
        model=config["llm"]["model"],
        temperature=config["llm"]["temperature"],
        max_tokens=config["llm"]["max_tokens"],
    )

    # Agents
    router = QueryRouter(llm_client=llm)
    generator = GeneratorAgent(llm_client=llm)
    evaluator = EvaluatorAgent(
        llm_client=llm,
        metrics=config["agents"]["evaluator"]["metrics"],
        threshold=config["agents"]["evaluator"]["threshold"],
    )

    # Experiment tracker
    tracker = ExperimentTracker(
        output_dir=config["tracking"]["output_dir"],
    )
    tracker.set_config(config)

    # Orchestrator
    orchestrator = AgentOrchestrator(
        router=router,
        retriever=retriever,
        generator=generator,
        evaluator=evaluator,
        experiment_tracker=tracker,
    )

    return orchestrator


def run_interactive(config_path: str = "./config/config.yaml"):
    """Interactive CLI for testing the pipeline."""
    print("\nBuilding pipeline...")
    pipeline = build_pipeline(config_path)
    print("Ready! Type your questions (Ctrl+C to quit)\n")

    try:
        while True:
            query = input("\nYou: ").strip()
            if not query:
                continue

            print("Processing...")
            result = pipeline.process_query(query, evaluate=True)

            print(f"\nCategory: {result['category']}")
            print(f"Answer: {result['answer']}")

            if result.get("sources"):
                print(f"\nSources:")
                for s in result["sources"]:
                    print(f"  {s}")

            if result.get("evaluation"):
                ev = result["evaluation"]
                print(f"\nEvaluation (aggregate: {ev['aggregate_score']:.3f})")
                for metric, score in ev["scores"].items():
                    status = "PASS" if score >= 0.7 else "FAIL"
                    print(f"  {metric}: {score:.3f} [{status}]")

            print(f"\nLatency: {result['total_latency_ms']}ms")

    except KeyboardInterrupt:
        print("\n\nSaving experiment data...")
        pipeline.tracker.save()
        summary = pipeline.get_performance_summary()
        print(f"\nSession summary:")
        print(f"  Queries: {summary['total_queries']}")
        if summary.get("avg_evaluation_scores"):
            print(f"  Avg scores: {summary['avg_evaluation_scores']}")
        print("Done!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run inference pipeline")
    parser.add_argument("--config", default="./config/config.yaml")
    args = parser.parse_args()
    run_interactive(args.config)
