"""Baseline scheduling methods."""
from __future__ import annotations

from typing import Dict

import pandas as pd

from .data_generator import ACCELERATORS


def fastest_device_baseline(nodes: pd.DataFrame, edges: pd.DataFrame | None = None) -> Dict[int, str]:
    """Assign every operator to the accelerator with lowest standalone latency.

    This is a common local baseline. It ignores graph structure, contention, and
    transfer cost, which makes it a useful reference point for the improved method.
    """
    assignment: Dict[int, str] = {}
    for _, row in nodes.iterrows():
        latencies = {acc: float(row[f"lat_{acc}"]) for acc in ACCELERATORS}
        assignment[int(row["node_id"])] = min(latencies, key=latencies.get)
    return assignment


def single_gpu_baseline(nodes: pd.DataFrame, edges: pd.DataFrame | None = None) -> Dict[int, str]:
    """Place the full graph on GPU to avoid transfer overhead."""
    return {int(row["node_id"]): "gpu" for _, row in nodes.iterrows()}
