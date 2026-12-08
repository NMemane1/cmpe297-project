"""Generate all report figures by running test queries through the pipeline."""
from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.pipeline.inference import build_pipeline
from src.evaluation.dashboard import (
    plot_evaluation_radar, plot_metric_bars, plot_latency_distribution,
    plot_category_distribution, plot_score_trends, generate_full_report,
)

QUERIES = [
    "What is Retrieval-Augmented Generation?",
    "Compare naive RAG vs modular RAG approaches",
    "Why does chunking strategy matter for RAG quality?",
    "Summarize the key components of an LLM agent",
    "What are the main evaluation metrics for RAG systems?",
    "How do multi-agent systems improve over single agents?",
    "What is MLOps and why is it important?",
    "Compare different experiment tracking tools",
    "Explain the challenges of deploying ML models to production",
    "What role does data augmentation play in model training?",
    "How does cross-encoder reranking improve retrieval precision?",
    "What are the differences between working memory and semantic memory in agents?",
]

def main():
    output = Path("./reports/figures")
    output.mkdir(parents=True, exist_ok=True)

    print("Building pipeline...")
    pipeline = build_pipeline()

    print(f"\nRunning {len(QUERIES)} queries...\n")
    results = pipeline.batch_process(QUERIES, evaluate=True)

    # Save experiment
    pipeline.tracker.save()

    # Collect data
    all_scores = {"faithfulness": [], "relevance": [], "coherence": [], "completeness": []}
    latencies = []
    categories = {}
    query_data = []

    for r in results:
        latencies.append(r["total_latency_ms"])
        cat = r.get("category", "FACTUAL")
        categories[cat] = categories.get(cat, 0) + 1

        if r.get("evaluation") and r["evaluation"].get("scores"):
            for m, s in r["evaluation"]["scores"].items():
                if m in all_scores:
                    all_scores[m].append(s)
            query_data.append({
                "latency_ms": r["total_latency_ms"],
                "eval_scores": r["evaluation"]["scores"],
                "eval_aggregate": r["evaluation"]["aggregate_score"],
                "eval_passed": r["evaluation"]["passed"],
            })

    avg_scores = {m: np.mean(s) for m, s in all_scores.items() if s}

    # Generate figures
    print("\nGenerating report figures...")

    # 1. Radar chart
    plot_evaluation_radar(avg_scores, "Average Evaluation Scores",
                         str(output / "radar_scores.png"))
    print("  radar_scores.png")

    # 2. Metric bars
    plot_metric_bars(avg_scores, "Metric Breakdown",
                    str(output / "metric_bars.png"))
    print("  metric_bars.png")

    # 3. Latency distribution
    plot_latency_distribution(latencies, save_path=str(output / "latency_distribution.png"))
    print("  latency_distribution.png")

    # 4. Category distribution
    plot_category_distribution(categories, save_path=str(output / "category_distribution.png"))
    print("  category_distribution.png")

    # 5. Score trends
    plot_score_trends(query_data, save_path=str(output / "score_trends.png"))
    print("  score_trends.png")

    # 6. Heatmap
    if query_data:
        score_matrix = []
        for q in query_data:
            row = [q["eval_scores"].get(m, 0) for m in ["faithfulness", "relevance", "coherence", "completeness"]]
            score_matrix.append(row)
        score_matrix = np.array(score_matrix)

        fig, ax = plt.subplots(figsize=(10, max(6, len(score_matrix) * 0.5)))
        sns.heatmap(score_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
                   xticklabels=["Faithfulness", "Relevance", "Coherence", "Completeness"],
                   yticklabels=[f"Q{i+1}" for i in range(len(score_matrix))],
                   vmin=0, vmax=1, ax=ax, linewidths=0.5)
        ax.set_title("Evaluation Score Heatmap", fontsize=14, fontweight="bold")
        plt.tight_layout()
        fig.savefig(str(output / "score_heatmap.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("  score_heatmap.png")

    # 7. Correlation matrix
    if len(all_scores["faithfulness"]) > 2:
        import pandas as pd
        df = pd.DataFrame({
            "Faithfulness": all_scores["faithfulness"],
            "Relevance": all_scores["relevance"],
            "Coherence": all_scores["coherence"],
            "Completeness": all_scores["completeness"],
        })
        fig, ax = plt.subplots(figsize=(8, 6))
        corr = df.corr()
        sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                   fmt=".2f", ax=ax, square=True)
        ax.set_title("Metric Correlation Matrix", fontsize=14, fontweight="bold")
        plt.tight_layout()
        fig.savefig(str(output / "correlation_matrix.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print("  correlation_matrix.png")

    # 8. Chunk distribution
    from src.data.loader import DocumentLoader
    from src.data.preprocessor import RecursiveChunker
    loader = DocumentLoader("./data/sample")
    docs = loader.load_all()
    chunker = RecursiveChunker(chunk_size=512, chunk_overlap=50)
    chunks = []
    for doc in docs:
        chunks.extend(chunker.chunk_document(doc))

    chunk_sizes = [len(c.text) for c in chunks]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(chunk_sizes, bins=15, color="#4F46E5", alpha=0.75, edgecolor="white")
    ax.axvline(np.mean(chunk_sizes), color="red", linestyle="--",
              label=f"Mean: {np.mean(chunk_sizes):.0f} chars")
    ax.set_xlabel("Chunk Size (characters)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Document Chunk Size Distribution", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(str(output / "chunk_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  chunk_distribution.png")

    # 9. Embedding t-SNE
    from src.data.embeddings import EmbeddingModel
    embed_model = EmbeddingModel(model_name="all-MiniLM-L6-v2")
    texts = [c.text for c in chunks]
    embeddings = embed_model.embed_texts(texts, show_progress=False)

    from sklearn.manifold import TSNE
    perp = min(5, len(embeddings) - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
    coords = tsne.fit_transform(embeddings)

    doc_labels = [c.metadata.get("filename", "unknown") for c in chunks]
    unique_docs = list(set(doc_labels))

    fig, ax = plt.subplots(figsize=(10, 8))
    colors_map = plt.cm.Set2(np.linspace(0, 1, len(unique_docs)))
    for i, doc_name in enumerate(unique_docs):
        mask = np.array([l == doc_name for l in doc_labels])
        ax.scatter(coords[mask, 0], coords[mask, 1], label=doc_name[:20],
                  alpha=0.7, s=80, edgecolors="white", linewidth=0.5, c=[colors_map[i]])

    ax.set_title("Document Chunk Embeddings (t-SNE)", fontsize=14, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    plt.tight_layout()
    fig.savefig(str(output / "embedding_tsne.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  embedding_tsne.png")

    # Summary
    summary = pipeline.get_performance_summary()
    print(f"\n{'='*60}")
    print(f"  REPORT GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"  Queries processed: {summary['total_queries']}")
    print(f"  Pass rate: {summary['pass_rate']*100:.1f}%")
    print(f"  Avg latency: {summary['avg_latency_ms']}ms")
    if summary.get("avg_evaluation_scores"):
        print(f"  Avg scores:")
        for m, s in summary["avg_evaluation_scores"].items():
            print(f"    {m}: {s:.3f}")
    print(f"\n  Figures saved to: {output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
