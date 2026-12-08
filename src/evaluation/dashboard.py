"""
Visualization module for generating evaluation charts and dashboards.
Produces matplotlib/plotly figures for the report and Streamlit app.
"""
from __future__ import annotations


import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# consistent color palette across all charts
COLORS = {
    "primary": "#4F46E5",
    "secondary": "#7C3AED",
    "success": "#059669",
    "warning": "#D97706",
    "danger": "#DC2626",
    "info": "#0891B2",
    "faithfulness": "#4F46E5",
    "relevance": "#059669",
    "coherence": "#D97706",
    "completeness": "#7C3AED",
}


def plot_evaluation_radar(scores: dict, title: str = "Evaluation Scores",
                          save_path: Optional[str] = None) -> plt.Figure:
    """Spider/radar chart showing scores across evaluation dimensions."""
    metrics = list(scores.keys())
    values = list(scores.values())

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    values_plot = values + [values[0]]
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(angles, values_plot, color=COLORS["primary"], alpha=0.2)
    ax.plot(angles, values_plot, color=COLORS["primary"], linewidth=2, marker="o", markersize=8)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.capitalize() for m in metrics], size=12, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], size=9, color="gray")
    ax.set_title(title, size=16, fontweight="bold", pad=20)

    # draw threshold ring
    threshold_angles = np.linspace(0, 2 * np.pi, 100)
    ax.plot(threshold_angles, [0.7] * 100, color=COLORS["danger"],
            linestyle="--", linewidth=1, alpha=0.5)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_metric_bars(scores: dict, title: str = "Metric Breakdown",
                     save_path: Optional[str] = None) -> plt.Figure:
    """Horizontal bar chart of evaluation metrics with pass/fail coloring."""
    metrics = list(scores.keys())
    values = list(scores.values())
    colors = [COLORS.get(m, COLORS["primary"]) for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(metrics, values, color=colors, height=0.6, alpha=0.85)

    ax.axvline(x=0.7, color=COLORS["danger"], linestyle="--", linewidth=1.5, alpha=0.7)
    ax.text(0.71, len(metrics) - 0.5, "threshold", color=COLORS["danger"],
            fontsize=10, va="center")

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontweight="bold", fontsize=11)

    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Score", fontsize=12)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_latency_distribution(latencies: list[int], title: str = "Query Latency Distribution",
                              save_path: Optional[str] = None) -> plt.Figure:
    """Histogram of query processing times."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(latencies, bins=20, color=COLORS["primary"], alpha=0.75, edgecolor="white")

    mean_lat = np.mean(latencies)
    p95_lat = np.percentile(latencies, 95)
    ax.axvline(mean_lat, color=COLORS["success"], linestyle="--", linewidth=2, label=f"Mean: {mean_lat:.0f}ms")
    ax.axvline(p95_lat, color=COLORS["warning"], linestyle="--", linewidth=2, label=f"P95: {p95_lat:.0f}ms")

    ax.set_xlabel("Latency (ms)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_category_distribution(categories: dict, title: str = "Query Categories",
                               save_path: Optional[str] = None) -> plt.Figure:
    """Pie chart of query type distribution."""
    fig, ax = plt.subplots(figsize=(8, 8))
    color_list = [COLORS["primary"], COLORS["secondary"], COLORS["success"], COLORS["warning"]]

    wedges, texts, autotexts = ax.pie(
        categories.values(), labels=categories.keys(),
        colors=color_list[:len(categories)],
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 12},
    )
    for t in autotexts:
        t.set_fontweight("bold")
    ax.set_title(title, fontsize=16, fontweight="bold")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_score_trends(run_queries: list[dict], title: str = "Score Trends Across Queries",
                      save_path: Optional[str] = None) -> plt.Figure:
    """Line chart showing how evaluation scores change across queries."""
    fig, ax = plt.subplots(figsize=(12, 6))

    metric_series = {}
    for q in run_queries:
        for metric, score in q.get("eval_scores", {}).items():
            if metric not in metric_series:
                metric_series[metric] = []
            metric_series[metric].append(score)

    for metric, scores in metric_series.items():
        color = COLORS.get(metric, COLORS["primary"])
        ax.plot(range(1, len(scores) + 1), scores, marker="o", color=color,
                linewidth=2, markersize=6, label=metric.capitalize())

    ax.axhline(y=0.7, color=COLORS["danger"], linestyle="--", alpha=0.5, label="Threshold")
    ax.set_xlabel("Query #", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def plot_retrieval_analysis(chunks_data: list[dict],
                            title: str = "Retrieval Score Distribution",
                            save_path: Optional[str] = None) -> plt.Figure:
    """Scatter plot of retrieval scores with source file coloring."""
    fig, ax = plt.subplots(figsize=(10, 6))

    scores = [c.get("score", 0) for c in chunks_data]
    positions = list(range(len(scores)))

    scatter = ax.scatter(positions, scores, c=scores, cmap="RdYlGn",
                        s=100, edgecolors="white", linewidth=1.5, vmin=0, vmax=1)
    plt.colorbar(scatter, label="Relevance Score")

    ax.axhline(y=0.5, color=COLORS["warning"], linestyle="--", alpha=0.5)
    ax.set_xlabel("Chunk Index", fontsize=12)
    ax.set_ylabel("Relevance Score", fontsize=12)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def generate_full_report(experiment_data: dict, output_dir: str = "./reports/figures"):
    """Generate all dashboard figures from an experiment run."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    summary = experiment_data.get("summary", {})
    queries = experiment_data.get("queries", [])

    if summary.get("avg_eval_scores"):
        plot_evaluation_radar(
            summary["avg_eval_scores"],
            title="Average Evaluation Scores",
            save_path=str(output / "radar_scores.png"),
        )
        plot_metric_bars(
            summary["avg_eval_scores"],
            title="Metric Breakdown",
            save_path=str(output / "metric_bars.png"),
        )

    latencies = [q["latency_ms"] for q in queries if q.get("latency_ms")]
    if latencies:
        plot_latency_distribution(
            latencies,
            save_path=str(output / "latency_distribution.png"),
        )

    if summary.get("category_distribution"):
        plot_category_distribution(
            summary["category_distribution"],
            save_path=str(output / "category_distribution.png"),
        )

    if queries and any(q.get("eval_scores") for q in queries):
        plot_score_trends(
            queries,
            save_path=str(output / "score_trends.png"),
        )

    print(f"Report figures saved to {output}")
