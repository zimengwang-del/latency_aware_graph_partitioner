# Latency-Aware Graph Partitioner

## Project overview

`latency_aware_graph_partitioner` is a Python research prototype for cross-accelerator graph partitioning in recommender-system inference. It models each inference request as a directed acyclic graph of operators and compares simple scheduling baselines against an improved critical-path-aware partitioning method.

The repository is intentionally focused: it does not attempt to build a production inference platform. Instead, it provides a reproducible laptop-scale experiment that demonstrates how graph structure, accelerator heterogeneity, transfer overhead, and runtime prediction can be combined into a practical scheduling prototype.

## Research problem

Modern recommendation inference pipelines often combine embedding lookups, feature-crossing operators, dense projections, interaction blocks, normalization, and ranking heads. These operators may run differently across CPU, GPU, and specialized accelerators. A naive scheduler may choose the fastest standalone device for each operator but create excessive cross-device transfer overhead and accelerator congestion.

This project studies one narrow problem:

> Can a lightweight graph-aware scheduler reduce end-to-end recommender inference latency by jointly considering predicted operator runtime, DAG criticality, device load, and cross-accelerator transfer cost?

## Why the topic matters

Efficient recommender inference is important for large-scale digital services, cloud-native analytics, online marketplaces, and real-time decision systems. Better scheduling can reduce latency and resource waste, especially when heterogeneous hardware is used under strict service-level requirements.

## Repository structure

```text
latency_aware_graph_partitioner/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
  outputs/
    generated after running experiments
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the complete experiment:

```bash
python experiments/run_experiment.py --n-requests 80 --seed 42
```

Run tests:

```bash
pytest -q
```

## Methodology summary

The prototype includes three scheduling methods:

1. **Fastest-device baseline**: assigns each operator to the accelerator with the lowest standalone latency.
2. **Single-GPU baseline**: places the full graph on GPU to avoid cross-device transfer.
3. **Critical-path-aware partitioner**: uses a learned runtime predictor and a graph-aware scoring rule that includes predicted execution latency, parent transfer cost, current device load, and node criticality.

The experiment evaluates:

- end-to-end request makespan;
- transfer latency;
- energy proxy;
- load-balance gap;
- number of cross-device edges;
- percentage improvement relative to the fastest-device baseline.

## Example output

After running the experiment, files are written to `outputs/`:

```text
synthetic_nodes.csv
synthetic_edges.csv
request_level_results.csv
summary_metrics.csv
bottleneck_attribution.csv
experiment_report.json
method_comparison.png
transfer_vs_latency.png
```

The console output includes the runtime predictor's training MAE/R2, summary metrics, and mean makespan improvement for the improved scheduler.

## Limitations

This is a research prototype using synthetic data. It does not claim hardware benchmarking results. The runtime model and transfer-cost model are simplified and intended to make the scheduling logic reproducible and inspectable.

## Future work

Future extensions could include integration with real model traces, queueing-aware online scheduling, richer accelerator memory constraints, multi-request batching, and comparison against integer-programming or reinforcement-learning schedulers.

## Disclaimer

This repository is a research prototype. It is designed for methodology demonstration, reproducibility, and applied systems research exploration rather than production deployment.
