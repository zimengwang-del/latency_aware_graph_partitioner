"""Evaluation functions for graph scheduling experiments."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .data_generator import ACCELERATORS, _transfer_cost


def _node_latency(row: pd.Series, acc: str, use_predicted: bool = False) -> float:
    col = f"pred_{acc}" if use_predicted and f"pred_{acc}" in row.index else f"lat_{acc}"
    return float(row[col])


def evaluate_schedule(nodes: pd.DataFrame, edges: pd.DataFrame, assignment: Dict[int, str], use_predicted: bool = False) -> Dict[str, float]:
    """Evaluate makespan, transfer overhead, energy proxy, and balance for one graph.

    The simulator is intentionally lightweight: each accelerator executes assigned
    operators sequentially when their dependencies are satisfied. Communication
    cost is added when adjacent operators are assigned to different accelerators.
    """
    finish_times: Dict[int, float] = {}
    device_available = {acc: 0.0 for acc in ACCELERATORS}
    row_map = {int(r.node_id): r for _, r in nodes.iterrows()}
    energy_factor = {"cpu": 1.0, "gpu": 1.55, "npu": 1.25}
    transfer_total = 0.0

    for node_id in sorted(row_map):
        row = row_map[node_id]
        acc = assignment[node_id]
        parent_edges = edges[edges["dst"] == node_id]
        ready = 0.0
        for _, e in parent_edges.iterrows():
            src = int(e["src"])
            src_acc = assignment[src]
            comm = _transfer_cost(src_acc, acc, float(e["tensor_mb"]))
            transfer_total += comm
            ready = max(ready, finish_times[src] + comm)
        start = max(ready, device_available[acc])
        finish = start + _node_latency(row, acc, use_predicted=use_predicted)
        finish_times[node_id] = finish
        device_available[acc] = finish

    makespan = max(finish_times.values()) if finish_times else 0.0
    compute_latency = sum(_node_latency(row_map[n], assignment[n], use_predicted=use_predicted) for n in row_map)
    energy = sum(_node_latency(row_map[n], assignment[n], use_predicted=use_predicted) * energy_factor[assignment[n]] for n in row_map)
    loads = np.array([device_available[a] for a in ACCELERATORS])
    balance_gap = float(loads.max() - loads.min())
    cross_edges = 0
    for _, e in edges.iterrows():
        cross_edges += int(assignment[int(e["src"])] != assignment[int(e["dst"])])
    return {
        "makespan_ms": float(makespan),
        "compute_latency_ms": float(compute_latency),
        "transfer_latency_ms": float(transfer_total),
        "energy_proxy": float(energy),
        "balance_gap_ms": balance_gap,
        "cross_device_edges": float(cross_edges),
    }


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate request-level results by scheduling strategy."""
    metrics = ["makespan_ms", "transfer_latency_ms", "energy_proxy", "balance_gap_ms", "cross_device_edges"]
    return results.groupby("method")[metrics].agg(["mean", "median", "std"]).round(3)


def add_improvement_columns(results: pd.DataFrame, baseline_name: str = "baseline_fastest_device") -> pd.DataFrame:
    """Add per-request improvement percentages relative to the baseline."""
    base = results[results["method"] == baseline_name][["request_id", "makespan_ms", "energy_proxy"]]
    base = base.rename(columns={"makespan_ms": "baseline_makespan_ms", "energy_proxy": "baseline_energy_proxy"})
    merged = results.merge(base, on="request_id", how="left")
    merged["makespan_improvement_pct"] = 100 * (merged["baseline_makespan_ms"] - merged["makespan_ms"]) / merged["baseline_makespan_ms"]
    merged["energy_improvement_pct"] = 100 * (merged["baseline_energy_proxy"] - merged["energy_proxy"]) / merged["baseline_energy_proxy"]
    return merged
