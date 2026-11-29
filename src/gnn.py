"""Small dense PyTorch GNNs for controlled, constant-feature graph experiments."""

import torch
from torch import nn

from src.wl.refinement import validate_graph


def graph_tensors(graph, *, dtype=torch.float32):
    """Return adjacency and all-one features in graph insertion order.

    Vertex names never become features. Dense matrices keep the small examples
    inspectable; this implementation is not intended for large sparse graphs.
    """
    graph = validate_graph(graph)
    vertices = list(graph)
    if not vertices:
        raise ValueError("A GNN example must have at least one vertex")
    index = {vertex: i for i, vertex in enumerate(vertices)}
    adjacency = torch.zeros((len(vertices), len(vertices)), dtype=dtype)
    for vertex, neighbors in graph.items():
        for neighbor in neighbors:
            adjacency[index[vertex], index[neighbor]] = 1
    return adjacency, torch.ones((len(vertices), 1), dtype=dtype)


def batch_graphs(graphs):
    """Batch (adjacency, features) pairs as a disjoint union."""
    if not graphs:
        raise ValueError("Cannot batch an empty graph list")
    adjacency = torch.block_diag(*(a for a, _ in graphs))
    features = torch.cat([x for _, x in graphs])
    membership = torch.cat([
        torch.full((len(x),), i, dtype=torch.long, device=x.device)
        for i, (_, x) in enumerate(graphs)
    ])
    return adjacency, features, membership


def aggregate(adjacency, features, mode="sum"):
    """Aggregate neighbors, excluding self unless adjacency contains a loop.

    An isolated vertex receives a zero vector for all three operations.
    """
    if mode == "sum":
        return adjacency @ features
    if mode == "mean":
        return (adjacency @ features) / adjacency.sum(1, keepdim=True).clamp_min(1)
    if mode == "max":
        values = features.unsqueeze(0).expand(len(adjacency), -1, -1)
        masked = values.masked_fill(~adjacency.bool().unsqueeze(-1), -torch.inf)
        result = masked.amax(dim=1)
        return torch.where(torch.isfinite(result), result, torch.zeros_like(result))
    raise ValueError("Aggregation must be sum, mean or max")


def pool_nodes(features, membership, mode="sum"):
    """Permutation-invariant readout, separately for each graph in a batch."""
    count = int(membership.max().item()) + 1
    if mode in ("sum", "mean"):
        result = features.new_zeros((count, features.shape[1]))
        result.index_add_(0, membership, features)
        if mode == "mean":
            sizes = torch.bincount(membership, minlength=count).to(features.dtype)
            result = result / sizes.unsqueeze(1)
        return result
    if mode == "max":
        return torch.stack([features[membership == i].amax(0) for i in range(count)])
    raise ValueError("Readout must be sum, mean or max")


class GCNLayer(nn.Module):
    """Kipf-Welling layer: D^-1/2 (A+I) D^-1/2 H W + b."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, adjacency, features):
        with_self = adjacency + torch.eye(
            len(adjacency), dtype=adjacency.dtype, device=adjacency.device
        )
        inv_degree = with_self.sum(1).rsqrt()
        normalized = inv_degree[:, None] * with_self * inv_degree[None, :]
        return self.linear(normalized @ features)


class GINLayer(nn.Module):
    """GIN sum update with trainable epsilon and a two-layer MLP."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.epsilon = nn.Parameter(torch.zeros(()))
        self.mlp = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.ReLU(),
            nn.Linear(out_features, out_features),
        )

    def forward(self, adjacency, features):
        combined = (1 + self.epsilon) * features + aggregate(adjacency, features)
        return self.mlp(combined)


class GraphClassifier(nn.Module):
    """GCN or GIN with pooled representations concatenated across all depths.

    Both architectures use the same readout/head, with constant input features
    in the experiments. Finite trained GINs are not guaranteed to realize every
    distinction that 1-WL can make.
    """

    def __init__(self, architecture="gin", hidden_dim=16, layers=3, readout="sum"):
        super().__init__()
        if architecture not in ("gcn", "gin"):
            raise ValueError("Architecture must be gcn or gin")
        if hidden_dim < 1 or layers < 1:
            raise ValueError("hidden_dim and layers must be positive")
        if readout not in ("sum", "mean", "max"):
            raise ValueError("Readout must be sum, mean or max")
        layer_type = GCNLayer if architecture == "gcn" else GINLayer
        dimensions = [1] + [hidden_dim] * layers
        self.layers = nn.ModuleList([
            layer_type(dimensions[i], dimensions[i + 1]) for i in range(layers)
        ])
        self.readout = readout
        self.head = nn.Linear(1 + hidden_dim * layers, 2)

    def embed(self, adjacency, features, membership=None):
        if membership is None:
            membership = torch.zeros(len(features), dtype=torch.long, device=features.device)
        representations = [pool_nodes(features, membership, self.readout)]
        for layer in self.layers:
            features = torch.relu(layer(adjacency, features))
            representations.append(pool_nodes(features, membership, self.readout))
        return torch.cat(representations, dim=1)

    def forward(self, adjacency, features, membership=None):
        return self.head(self.embed(adjacency, features, membership))
