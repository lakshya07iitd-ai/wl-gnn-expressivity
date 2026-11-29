import pytest
import torch

from experiments.run_experiments import graph_pairs
from src.gnn import (
    GCNLayer,
    GINLayer,
    GraphClassifier,
    aggregate,
    batch_graphs,
    graph_tensors,
)


def test_gcn_hand_computed_two_node_example():
    layer = GCNLayer(1, 1).double()
    with torch.no_grad():
        layer.linear.weight.fill_(1)
        layer.linear.bias.zero_()
    a = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.double)
    x = torch.tensor([[2.0], [4.0]], dtype=torch.double)
    torch.testing.assert_close(layer(a, x), torch.tensor([[3.0], [3.0]], dtype=torch.double))


def test_gin_counts_neighbours_including_self():
    layer = GINLayer(1, 1)
    with torch.no_grad():
        for module in layer.mlp:
            if isinstance(module, torch.nn.Linear):
                module.weight.fill_(1)
                module.bias.zero_()
    a, x = graph_tensors({0: [1], 1: [0, 2], 2: [1]})
    torch.testing.assert_close(layer(a, x), torch.tensor([[2.0], [3.0], [2.0]]))


@pytest.mark.parametrize("mode", ["sum", "mean", "max"])
def test_isolated_node_aggregation(mode):
    a = torch.zeros(1, 1)
    torch.testing.assert_close(
        aggregate(a, torch.tensor([[2.0, 3.0]]), mode), torch.zeros(1, 2)
    )


@pytest.mark.parametrize("architecture", ["gcn", "gin"])
@pytest.mark.parametrize("readout", ["sum", "mean", "max"])
def test_permutation_invariance_and_disjoint_batching(architecture, readout):
    torch.manual_seed(12)
    model = GraphClassifier(architecture, hidden_dim=4, layers=2, readout=readout).double()
    a, x = graph_tensors(graph_pairs()["path6_vs_star6"][0], dtype=torch.double)
    x = torch.arange(1.0, 7.0, dtype=torch.double).reshape(-1, 1)
    p = torch.tensor([3, 1, 5, 0, 2, 4])
    original = model(a, x)
    torch.testing.assert_close(original, model(a[p][:, p], x[p]))
    ba, bx, membership = batch_graphs([(a, x), (a[p][:, p], x[p])])
    torch.testing.assert_close(model(ba, bx, membership), original.repeat(2, 1))


@pytest.mark.parametrize("architecture", ["gcn", "gin"])
def test_wl_counterexample_stays_collapsed(architecture):
    torch.manual_seed(7)
    model = GraphClassifier(architecture, hidden_dim=8, layers=4).double()
    tensors = [
        graph_tensors(g, dtype=torch.double) for g in graph_pairs()["cycle6_vs_two_triangles"]
    ]
    a, x, b = batch_graphs(tensors)
    embeddings = model.embed(a, x, b)
    torch.testing.assert_close(embeddings[0], embeddings[1], atol=1e-10, rtol=1e-10)


def test_regular_degree_collision_gcn_but_not_positive_gin():
    tensors = [graph_tensors(g, dtype=torch.double) for g in graph_pairs()["cycle6_vs_k33"]]
    a, x, b = batch_graphs(tensors)
    for architecture in ("gcn", "gin"):
        model = GraphClassifier(architecture, hidden_dim=4, layers=2).double()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.fill_(0 if "epsilon" in name else 0.1)
        embeddings = model.embed(a, x, b)
        if architecture == "gcn":
            torch.testing.assert_close(embeddings[0], embeddings[1])
        else:
            assert torch.linalg.vector_norm(embeddings[0] - embeddings[1]).item() > 0.1


@pytest.mark.parametrize("architecture", ["gcn", "gin"])
def test_training_receives_finite_gradients(architecture):
    torch.manual_seed(4)
    model = GraphClassifier(architecture, hidden_dim=8, layers=2)
    a, x, b = batch_graphs([graph_tensors(g) for g in graph_pairs()["path6_vs_star6"]])
    loss = torch.nn.functional.cross_entropy(model(a, x, b), torch.tensor([0, 1]))
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.abs().sum().item() for g in gradients) > 0


def test_invalid_configuration_and_empty_graph():
    with pytest.raises(ValueError):
        graph_tensors({})
    with pytest.raises(ValueError):
        GraphClassifier("unknown")
    with pytest.raises(ValueError):
        GraphClassifier(layers=0)
