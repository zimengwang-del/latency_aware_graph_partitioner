"""Synthetic data generator for recommender inference graph scheduling.

The generated data represents request-specific directed acyclic graphs (DAGs)
with operators common in recommendation inference: embedding lookup, feature
crossing, dense projection, attention-style interaction, normalization, and
ranking heads. The data is synthetic and designed for reproducible research
experiments on a laptop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ACCELERATORS = ["cpu", "gpu", "npu"]
OP_TYPES = ["embed", "feature_cross", "dense", "interaction", "normalize", "rank"]


@dataclass(frozen=True)
class GeneratorConfig:
    n_requests: int = 80
    min_nodes: int = 14
    max_nodes: int = 30
    seed: int = 42


def _accelerator_latencies(op_type: str, compute_units: float, memory_mb: float, rng: np.random.Generator) -> Dict[str, float]:
    """Return synthetic execution latency estimates for each accelerator."""
    # Multipliers encode realistic tendencies without claiming measured hardware data.
    multipliers = {
        "embed": {"cpu": 1.4, "gpu": 0.95, "npu": 0.85},
        "feature_cross": {"cpu": 1.15, "gpu": 0.9, "npu": 0.95},
        "dense": {"cpu": 1.75, "gpu": 0.55, "npu": 0.65},
        "interaction": {"cpu": 2.1, "gpu": 0.62, "npu": 0.78},
        "normalize": {"cpu": 0.85, "gpu": 0.95, "npu": 1.1},
        "rank": {"cpu": 1.4, "gpu": 0.72, "npu": 0.82},
    }[op_type]
    base = 0.16 * compute_units + 0.035 * memory_mb
    noise = rng.normal(1.0, 0.06, size=3)
    return {acc: max(0.05, base * multipliers[acc] * noise[i]) for i, acc in enumerate(ACCELERATORS)}


def _transfer_cost(src_acc: str, dst_acc: str, tensor_mb: float) -> float:
    """Estimate transfer latency if adjacent operators run on different accelerators."""
    if src_acc == dst_acc:
        return 0.0
    pair_penalty = {
        frozenset(["cpu", "gpu"]): 0.050,
        frozenset(["cpu", "npu"]): 0.060,
        frozenset(["gpu", "npu"]): 0.085,
    }[frozenset([src_acc, dst_acc])]
    return pair_penalty * tensor_mb + 0.12


def generate_request_graph(request_id: int, n_nodes: int, rng: np.random.Generator) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate one synthetic inference DAG as node and edge data frames."""
    rows: List[Dict[str, object]] = []
    for node_id in range(n_nodes):
        # Early nodes are more likely embeddings; late nodes more likely ranking heads.
        if node_id < max(3, n_nodes // 5):
            op_type = rng.choice(["embed", "feature_cross", "normalize"], p=[0.65, 0.25, 0.10])
        elif node_id > int(n_nodes * 0.78):
            op_type = rng.choice(["dense", "interaction", "rank"], p=[0.35, 0.25, 0.40])
        else:
            op_type = rng.choice(OP_TYPES, p=[0.18, 0.18, 0.25, 0.20, 0.09, 0.10])

        compute_units = float(rng.gamma(shape=2.2, scale=4.5) + (3 if op_type in ["dense", "interaction"] else 0))
        memory_mb = float(rng.gamma(shape=2.0, scale=3.5) + (8 if op_type == "embed" else 0))
        output_mb = float(max(0.5, memory_mb * rng.uniform(0.25, 0.85)))
        fanout_hint = int(rng.integers(1, 5))
        lat = _accelerator_latencies(op_type, compute_units, memory_mb, rng)
        rows.append({
            "request_id": request_id,
            "node_id": node_id,
            "op_type": op_type,
            "compute_units": compute_units,
            "memory_mb": memory_mb,
            "output_mb": output_mb,
            "fanout_hint": fanout_hint,
            "lat_cpu": lat["cpu"],
            "lat_gpu": lat["gpu"],
            "lat_npu": lat["npu"],
        })

    edges: List[Dict[str, object]] = []
    for dst in range(1, n_nodes):
        # At least one predecessor ensures connected acyclic flow.
        max_parents = min(3, dst)
        n_parents = int(rng.integers(1, max_parents + 1))
        possible = np.arange(max(0, dst - 6), dst)
        parents = rng.choice(possible, size=min(n_parents, len(possible)), replace=False)
        for src in parents:
            tensor_mb = float(rows[int(src)]["output_mb"] * rng.uniform(0.65, 1.35))
            edges.append({"request_id": request_id, "src": int(src), "dst": int(dst), "tensor_mb": tensor_mb})
    return pd.DataFrame(rows), pd.DataFrame(edges)


def generate_dataset(config: GeneratorConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a set of independent inference requests."""
    rng = np.random.default_rng(config.seed)
    node_frames, edge_frames = [], []
    for request_id in range(config.n_requests):
        n_nodes = int(rng.integers(config.min_nodes, config.max_nodes + 1))
        nodes, edges = generate_request_graph(request_id, n_nodes, rng)
        node_frames.append(nodes)
        edge_frames.append(edges)
    return pd.concat(node_frames, ignore_index=True), pd.concat(edge_frames, ignore_index=True)


__all__ = ["ACCELERATORS", "GeneratorConfig", "generate_dataset", "_transfer_cost"]
