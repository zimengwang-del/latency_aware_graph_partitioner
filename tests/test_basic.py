from src.baseline import fastest_device_baseline
from src.data_generator import GeneratorConfig, generate_dataset
from src.evaluation import evaluate_schedule
from src.model import CriticalPathAwarePartitioner, RuntimePredictor
from src.preprocessing import compute_graph_features


def test_generator_produces_valid_tables():
    nodes, edges = generate_dataset(GeneratorConfig(n_requests=3, min_nodes=6, max_nodes=8, seed=1))
    assert not nodes.empty
    assert not edges.empty
    assert {"request_id", "node_id", "op_type", "lat_cpu", "lat_gpu", "lat_npu"}.issubset(nodes.columns)
    assert (edges["src"] < edges["dst"]).all()


def test_baseline_and_evaluation_run():
    nodes, edges = generate_dataset(GeneratorConfig(n_requests=1, min_nodes=8, max_nodes=8, seed=2))
    graph_nodes = compute_graph_features(nodes, edges)
    assignment = fastest_device_baseline(graph_nodes, edges)
    metrics = evaluate_schedule(graph_nodes, edges, assignment)
    assert metrics["makespan_ms"] > 0
    assert metrics["energy_proxy"] > 0


def test_predictor_and_partitioner_run():
    nodes, edges = generate_dataset(GeneratorConfig(n_requests=6, min_nodes=8, max_nodes=10, seed=3))
    frames = []
    for rid, frame in nodes.groupby("request_id"):
        frames.append(compute_graph_features(frame, edges[edges["request_id"] == rid]))
    nodes = __import__("pandas").concat(frames, ignore_index=True)
    predictor = RuntimePredictor(random_state=3).fit(nodes)
    graph_nodes = predictor.add_predictions(nodes[nodes["request_id"] == 0])
    graph_edges = edges[edges["request_id"] == 0]
    assignment = CriticalPathAwarePartitioner().schedule(graph_nodes, graph_edges)
    assert len(assignment) == len(graph_nodes)
    assert set(assignment.values()).issubset({"cpu", "gpu", "npu"})
