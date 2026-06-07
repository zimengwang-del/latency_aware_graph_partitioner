# Research Positioning

## Relation to the research field

This project is positioned at the intersection of cross-accelerator graph optimization, recommender-system inference, cloud-native analytics, and resource-aware AI systems. It reflects a systems-oriented research direction focused on improving how complex inference workloads are mapped onto heterogeneous computing resources.

The prototype connects to research themes such as:

- graph-level optimization for recommender inference;
- accelerator-aware scheduling;
- latency and transfer-cost modeling;
- cloud-native resource efficiency;
- interpretable bottleneck attribution for AI serving pipelines.

## Practical relevance

Large-scale recommendation systems support search, advertising, e-commerce, content ranking, digital platforms, and enterprise analytics. These systems often operate under strict latency and cost constraints. As inference pipelines become more complex and hardware becomes more heterogeneous, graph-level scheduling can influence service quality, infrastructure efficiency, and energy consumption.

A practical scheduler must do more than pick the fastest device for each operator. It must also consider graph dependencies, tensor movement, device congestion, and end-to-end request latency. This repository demonstrates those concerns in a compact and reproducible form.

## Technical implementation contribution

The repository demonstrates the ability to translate a research idea into a working technical artifact. It includes:

- a synthetic but structured DAG workload generator;
- preprocessing for graph features;
- two baseline schedulers;
- a learned runtime predictor;
- a critical-path-aware graph partitioning algorithm;
- request-level simulation and evaluation metrics;
- bottleneck attribution outputs;
- visualization scripts;
- methodology and limitation documentation;
- automated tests.

## Real-world impact

Although the implementation is a prototype, the problem it studies is relevant to real-world AI infrastructure. More efficient inference scheduling can help reduce avoidable latency, improve utilization of heterogeneous accelerators, and support more scalable recommendation services in cloud and enterprise environments.
