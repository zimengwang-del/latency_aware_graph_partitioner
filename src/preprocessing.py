"""Preprocessing utilities for DAG feature construction."""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def topological_nodes(nodes: pd.DataFrame) -> List[int]:
    """Return node identifiers in topological order.

    The generator creates node IDs in topological order, but keeping this helper
    makes the scheduling logic explicit and easy to replace for real DAG input.
    """
    return list(nodes.sort_values("node_id")["node_id"].astype(int))


def compute_graph_features(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Add dependency features such as in-degree, out-degree, and depth."""
    nodes = nodes.copy()
    indeg = edges.groupby("dst").size().to_dict()
    outdeg = edges.groupby("src").size().to_dict()
    depth: Dict[int, int] = {}
    for node_id in topological_nodes(nodes):
        parents = edges.loc[edges["dst"] == node_id, "src"].astype(int).tolist()
        depth[node_id] = 0 if not parents else max(depth[p] for p in parents) + 1
    nodes["in_degree"] = nodes["node_id"].map(indeg).fillna(0).astype(int)
    nodes["out_degree"] = nodes["node_id"].map(outdeg).fillna(0).astype(int)
    nodes["depth"] = nodes["node_id"].map(depth).astype(int)
    nodes["criticality_hint"] = nodes["depth"] * (1 + nodes["out_degree"]) + nodes["compute_units"] / 10.0
    return nodes


def build_latency_training_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Convert per-accelerator latency columns into a supervised learning table."""
    records = []
    for _, row in nodes.iterrows():
        for acc in ["cpu", "gpu", "npu"]:
            records.append({
                "op_type": row["op_type"],
                "accelerator": acc,
                "compute_units": row["compute_units"],
                "memory_mb": row["memory_mb"],
                "output_mb": row["output_mb"],
                "in_degree": row.get("in_degree", 0),
                "out_degree": row.get("out_degree", 0),
                "depth": row.get("depth", 0),
                "latency": row[f"lat_{acc}"],
            })
    return pd.DataFrame(records)


def split_by_request(nodes: pd.DataFrame, train_fraction: float = 0.7) -> tuple[list[int], list[int]]:
    """Split request IDs so train and test graphs are disjoint."""
    request_ids = sorted(nodes["request_id"].unique().astype(int).tolist())
    cutoff = max(1, int(len(request_ids) * train_fraction))
    return request_ids[:cutoff], request_ids[cutoff:]
