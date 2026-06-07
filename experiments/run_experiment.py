"""Run the full reproducible experiment.

Usage:
    python experiments/run_experiment.py --n-requests 80 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as a script from repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.baseline import fastest_device_baseline, single_gpu_baseline
from src.data_generator import GeneratorConfig, generate_dataset
from src.evaluation import add_improvement_columns, evaluate_schedule, summarize_results
from src.model import CriticalPathAwarePartitioner, RuntimePredictor, explain_bottlenecks
from src.preprocessing import compute_graph_features, split_by_request
from src.visualization import plot_method_comparison, plot_transfer_vs_latency


def run(n_requests: int, seed: int, output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    nodes, edges = generate_dataset(GeneratorConfig(n_requests=n_requests, seed=seed))
    feature_nodes = []
    for rid, frame in nodes.groupby("request_id"):
        feature_nodes.append(compute_graph_features(frame, edges[edges["request_id"] == rid]))
    nodes = pd.concat(feature_nodes, ignore_index=True)

    train_ids, test_ids = split_by_request(nodes)
    train_nodes = nodes[nodes["request_id"].isin(train_ids)]
    test_nodes = nodes[nodes["request_id"].isin(test_ids)]

    predictor = RuntimePredictor(random_state=seed).fit(train_nodes)
    partitioner = CriticalPathAwarePartitioner()

    records = []
    bottleneck_frames = []
    for rid, graph_nodes in test_nodes.groupby("request_id"):
        graph_edges = edges[edges["request_id"] == rid]
        graph_nodes = predictor.add_predictions(graph_nodes)
        methods = {
            "baseline_fastest_device": fastest_device_baseline(graph_nodes, graph_edges),
            "baseline_single_gpu": single_gpu_baseline(graph_nodes, graph_edges),
            "critical_path_partitioner": partitioner.schedule(graph_nodes, graph_edges),
        }
        for method, assignment in methods.items():
            metrics = evaluate_schedule(graph_nodes, graph_edges, assignment, use_predicted=False)
            metrics.update({"request_id": int(rid), "method": method, "n_nodes": len(graph_nodes), "n_edges": len(graph_edges)})
            records.append(metrics)
        best_assignment = methods["critical_path_partitioner"]
        b = explain_bottlenecks(graph_nodes, graph_edges, best_assignment, top_k=6)
        b.insert(0, "request_id", int(rid))
        bottleneck_frames.append(b)

    results = pd.DataFrame(records)
    results = add_improvement_columns(results)
    summary = summarize_results(results)
    bottlenecks = pd.concat(bottleneck_frames, ignore_index=True)

    nodes.to_csv(out / "synthetic_nodes.csv", index=False)
    edges.to_csv(out / "synthetic_edges.csv", index=False)
    results.to_csv(out / "request_level_results.csv", index=False)
    summary.to_csv(out / "summary_metrics.csv")
    bottlenecks.to_csv(out / "bottleneck_attribution.csv", index=False)

    report = {
        "n_requests": n_requests,
        "seed": seed,
        "train_requests": len(train_ids),
        "test_requests": len(test_ids),
        "runtime_predictor_mae_ms": predictor.report_.mae_ms if predictor.report_ else None,
        "runtime_predictor_r2": predictor.report_.r2 if predictor.report_ else None,
        "outputs": [
            "synthetic_nodes.csv",
            "synthetic_edges.csv",
            "request_level_results.csv",
            "summary_metrics.csv",
            "bottleneck_attribution.csv",
            "method_comparison.png",
            "transfer_vs_latency.png",
        ],
    }
    (out / "experiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    plot_method_comparison(results, out / "method_comparison.png")
    plot_transfer_vs_latency(results, out / "transfer_vs_latency.png")

    print("Experiment complete.")
    print(f"Runtime predictor MAE: {report['runtime_predictor_mae_ms']:.3f} ms")
    print(f"Runtime predictor R2: {report['runtime_predictor_r2']:.3f}")
    print("\nSummary metrics:")
    print(summary)
    improved = results[results["method"] == "critical_path_partitioner"]["makespan_improvement_pct"].mean()
    print(f"\nMean makespan improvement vs fastest-device baseline: {improved:.2f}%")
    print(f"Outputs written to: {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run latency-aware graph partitioning experiment.")
    parser.add_argument("--n-requests", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.n_requests, args.seed, args.output_dir)
