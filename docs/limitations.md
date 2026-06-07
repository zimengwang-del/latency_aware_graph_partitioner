# Limitations

1. **Synthetic data only**

   The repository uses synthetic inference DAGs. This supports reproducibility and avoids dependence on private production traces, but it cannot fully represent real recommender workloads.

2. **Simplified accelerator model**

   CPU, GPU, and NPU behavior is represented through lightweight latency and transfer-cost models. The project does not claim measured performance on actual hardware.

3. **Sequential device execution assumption**

   The evaluator assumes each accelerator executes assigned operators sequentially. Real systems may include streams, kernel fusion, batching, prefetching, and overlap between compute and communication.

4. **Greedy partitioning**

   The improved scheduler is intentionally interpretable and efficient. It is not guaranteed to find a globally optimal graph partition.

5. **No production serving layer**

   The prototype focuses on scheduling methodology and experiment reproducibility. It does not implement deployment, autoscaling, tracing, or live service integration.
