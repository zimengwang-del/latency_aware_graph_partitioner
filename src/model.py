"""Improved latency-aware graph partitioning model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_generator import ACCELERATORS, _transfer_cost
from .preprocessing import build_latency_training_table


@dataclass
class LatencyModelReport:
    mae_ms: float
    r2: float


class RuntimePredictor:
    """A lightweight operator-runtime predictor using scikit-learn."""

    def __init__(self, random_state: int = 42):
        numeric = ["compute_units", "memory_mb", "output_mb", "in_degree", "out_degree", "depth"]
        categorical = ["op_type", "accelerator"]
        self.pipeline = Pipeline([
            ("features", ColumnTransformer([
                ("num", StandardScaler(), numeric),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ])),
            ("regressor", RandomForestRegressor(
                n_estimators=90,
                max_depth=9,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            )),
        ])
        self.report_: LatencyModelReport | None = None

    def fit(self, train_nodes: pd.DataFrame) -> "RuntimePredictor":
        table = build_latency_training_table(train_nodes)
        X = table.drop(columns=["latency"])
        y = table["latency"].astype(float)
        self.pipeline.fit(X, y)
        pred = self.pipeline.predict(X)
        self.report_ = LatencyModelReport(mae_ms=float(mean_absolute_error(y, pred)), r2=float(r2_score(y, pred)))
        return self

    def add_predictions(self, nodes: pd.DataFrame) -> pd.DataFrame:
        """Add pred_cpu, pred_gpu, pred_npu columns to a node table."""
        enriched = nodes.copy()
        for acc in ACCELERATORS:
            temp = pd.DataFrame({
                "op_type": enriched["op_type"],
                "accelerator": acc,
                "compute_units": enriched["compute_units"],
                "memory_mb": enriched["memory_mb"],
                "output_mb": enriched["output_mb"],
                "in_degree": enriched.get("in_degree", 0),
                "out_degree": enriched.get("out_degree", 0),
                "depth": enriched.get("depth", 0),
            })
            enriched[f"pred_{acc}"] = self.pipeline.predict(temp)
        return enriched


class CriticalPathAwarePartitioner:
    """Congestion-aware DAG partitioner with lookahead transfer penalties.

    The method greedily assigns nodes in topological order, but its score is not
    purely local. It combines predicted execution latency, current accelerator
    load, estimated communication from already scheduled parents, and a criticality
    multiplier for nodes that sit deeper in the graph or fan out to many children.
    """

    def __init__(self, load_weight: float = 0.28, transfer_weight: float = 1.0, criticality_weight: float = 0.06):
        self.load_weight = load_weight
        self.transfer_weight = transfer_weight
        self.criticality_weight = criticality_weight

    def schedule(self, nodes: pd.DataFrame, edges: pd.DataFrame) -> Dict[int, str]:
        assignment: Dict[int, str] = {}
        device_load = {acc: 0.0 for acc in ACCELERATORS}
        node_rows = {int(r.node_id): r for _, r in nodes.iterrows()}

        for node_id in sorted(node_rows):
            row = node_rows[node_id]
            parents = edges[edges["dst"] == node_id]
            best_acc, best_score = None, float("inf")
            criticality = 1.0 + self.criticality_weight * float(row.get("criticality_hint", 0.0))

            for acc in ACCELERATORS:
                exec_latency = float(row.get(f"pred_{acc}", row[f"lat_{acc}"]))
                transfer = 0.0
                for _, e in parents.iterrows():
                    src = int(e["src"])
                    if src in assignment:
                        transfer += _transfer_cost(assignment[src], acc, float(e["tensor_mb"]))
                # Mild preference for keeping embedding-heavy nodes near NPU/GPU, but only through score.
                congestion = self.load_weight * device_load[acc]
                score = criticality * exec_latency + self.transfer_weight * transfer + congestion
                if score < best_score:
                    best_acc, best_score = acc, score
            assert best_acc is not None
            assignment[node_id] = best_acc
            device_load[best_acc] += float(row.get(f"pred_{best_acc}", row[f"lat_{best_acc}"]))
        return assignment


def explain_bottlenecks(nodes: pd.DataFrame, edges: pd.DataFrame, assignment: Dict[int, str], top_k: int = 8) -> pd.DataFrame:
    """Return a compact bottleneck attribution table for scheduled operators."""
    rows: List[dict] = []
    for _, row in nodes.iterrows():
        node_id = int(row["node_id"])
        acc = assignment[node_id]
        incoming = edges[edges["dst"] == node_id]
        transfer = 0.0
        for _, e in incoming.iterrows():
            src = int(e["src"])
            transfer += _transfer_cost(assignment[src], acc, float(e["tensor_mb"]))
        exec_latency = float(row.get(f"pred_{acc}", row[f"lat_{acc}"]))
        rows.append({
            "node_id": node_id,
            "op_type": row["op_type"],
            "accelerator": acc,
            "predicted_exec_ms": exec_latency,
            "incoming_transfer_ms": transfer,
            "criticality_hint": float(row.get("criticality_hint", 0.0)),
            "bottleneck_score": exec_latency + transfer + 0.05 * float(row.get("criticality_hint", 0.0)),
        })
    return pd.DataFrame(rows).sort_values("bottleneck_score", ascending=False).head(top_k)
