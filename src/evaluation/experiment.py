"""
Lightweight experiment tracker that logs queries, metrics, and configurations
to JSON files. Provides the data that powers the evaluation dashboards.
"""
from __future__ import annotations


import json
import time
from pathlib import Path
from datetime import datetime
from typing import Optional


class ExperimentTracker:
    """
    Tracks experiments across runs. Each run gets a timestamped log file
    with all query results and aggregated metrics. No external dependencies
    needed — just JSON files on disk.
    """

    def __init__(self, output_dir: str = "./reports/experiments"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_file = self.output_dir / f"run_{self.run_id}.json"
        self.queries = []
        self.config = {}
        self.start_time = time.time()

    def set_config(self, config: dict):
        """Record the configuration used for this experiment run."""
        self.config = config

    def log_query(self, result: dict):
        """Log a single query result."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "query": result.get("query", ""),
            "category": result.get("category", ""),
            "latency_ms": result.get("total_latency_ms", 0),
            "sources_used": len(result.get("sources", [])),
        }

        if result.get("evaluation"):
            entry["eval_scores"] = result["evaluation"].get("scores", {})
            entry["eval_aggregate"] = result["evaluation"].get("aggregate_score", 0)
            entry["eval_passed"] = result["evaluation"].get("passed", False)

        self.queries.append(entry)

    def save(self) -> str:
        """Write the full experiment log to disk and return the filepath."""
        total_time = round(time.time() - self.start_time, 2)

        experiment = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": total_time,
            "config": self.config,
            "total_queries": len(self.queries),
            "summary": self._compute_summary(),
            "queries": self.queries,
        }

        with open(self.run_file, "w") as f:
            json.dump(experiment, f, indent=2)

        print(f"Experiment saved: {self.run_file}")
        return str(self.run_file)

    def load_run(self, run_id: str) -> Optional[dict]:
        """Load a previous experiment run by ID."""
        path = self.output_dir / f"run_{run_id}.json"
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return None

    def list_runs(self) -> list[dict]:
        """List all saved experiment runs with their summaries."""
        runs = []
        for path in sorted(self.output_dir.glob("run_*.json")):
            try:
                with open(path) as f:
                    data = json.load(f)
                runs.append({
                    "run_id": data["run_id"],
                    "timestamp": data["timestamp"],
                    "total_queries": data["total_queries"],
                    "summary": data.get("summary", {}),
                })
            except (json.JSONDecodeError, KeyError):
                continue
        return runs

    def _compute_summary(self) -> dict:
        """Aggregate metrics across all queries in this run."""
        if not self.queries:
            return {}

        latencies = [q["latency_ms"] for q in self.queries]
        categories = {}
        metric_totals = {}
        metric_counts = {}

        for q in self.queries:
            cat = q.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

            for metric, score in q.get("eval_scores", {}).items():
                metric_totals[metric] = metric_totals.get(metric, 0) + score
                metric_counts[metric] = metric_counts.get(metric, 0) + 1

        avg_scores = {
            m: round(metric_totals[m] / metric_counts[m], 3)
            for m in metric_totals
        }

        passed = sum(1 for q in self.queries if q.get("eval_passed", False))

        return {
            "avg_latency_ms": round(sum(latencies) / len(latencies)),
            "p95_latency_ms": round(sorted(latencies)[int(len(latencies) * 0.95)] if len(latencies) >= 2 else latencies[0]),
            "category_distribution": categories,
            "avg_eval_scores": avg_scores,
            "pass_rate": round(passed / len(self.queries), 3) if self.queries else 0,
        }
