# Methodology

## 1. Problem formulation

Each recommender inference request is represented as a directed acyclic graph. Nodes are operators and edges are intermediate tensors. Each operator has accelerator-specific latency estimates for CPU, GPU, and NPU-like devices. Each edge has a tensor size that contributes to cross-device transfer cost if its source and destination are assigned to different accelerators.

The objective is to reduce request-level makespan while avoiding excessive cross-device communication and accelerator congestion.

## 2. Synthetic graph generation

The generator creates DAGs with realistic operator categories used in recommender inference:

- embedding lookup;
- feature crossing;
- dense projection;
- feature interaction;
- normalization;
- ranking heads.

The synthetic data includes compute intensity, memory footprint, output tensor size, and per-accelerator latency. The values are generated from controlled distributions and are not presented as measured hardware numbers.

## 3. Baselines

### Fastest-device baseline

This baseline assigns each operator to the accelerator with the lowest standalone runtime. It is strong locally but may create cross-device communication overhead.

### Single-GPU baseline

This baseline keeps the whole graph on GPU. It avoids transfer overhead but may overload one device and can be suboptimal for embedding-heavy or memory-sensitive operators.

## 4. Improved method

The improved method has two stages.

### Runtime prediction

A lightweight random forest regression model predicts operator latency from:

- operator type;
- accelerator type;
- compute units;
- memory footprint;
- output tensor size;
- graph in-degree;
- graph out-degree;
- graph depth.

### Critical-path-aware partitioning

Nodes are scheduled in topological order. For each candidate accelerator, the scheduler calculates a score combining:

- predicted execution latency;
- estimated transfer cost from already scheduled parents;
- current accelerator load;
- graph criticality based on depth, fanout, and compute intensity.

The chosen accelerator is the one with the lowest score.

## 5. Evaluation metrics

The prototype reports:

- makespan in milliseconds;
- total compute latency;
- transfer latency;
- energy proxy;
- accelerator load-balance gap;
- number of cross-device edges;
- improvement percentage relative to the fastest-device baseline.

## 6. Reproducibility

All random generation is controlled by a seed. The main experiment can be reproduced with:

```bash
python experiments/run_experiment.py --n-requests 80 --seed 42
```
