"""Visualization helpers for experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_method_comparison(results: pd.DataFrame, output_path: str | Path) -> None:
    """Create a bar chart of mean makespan by method."""
    means = results.groupby("method")["makespan_ms"].mean().sort_values()
    ax = means.plot(kind="bar", figsize=(8, 4), title="Mean request makespan by scheduling method")
    ax.set_ylabel("Makespan (ms)")
    ax.set_xlabel("Method")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_transfer_vs_latency(results: pd.DataFrame, output_path: str | Path) -> None:
    """Scatter plot showing relationship between transfer overhead and makespan."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, frame in results.groupby("method"):
        ax.scatter(frame["transfer_latency_ms"], frame["makespan_ms"], label=method, alpha=0.7)
    ax.set_xlabel("Transfer latency (ms)")
    ax.set_ylabel("Makespan (ms)")
    ax.set_title("Transfer overhead versus request latency")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
