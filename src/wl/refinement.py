
from collections.abc import Iterable, Mapping, Sequence
from typing import Hashable


Graph = Mapping[Hashable, Iterable[Hashable]]
Colors = dict[Hashable, int]


def validate_graph(graph: Graph) -> dict[Hashable, list[Hashable]]:
    normalized = {}

    for vertex, neighbors in graph.items():
        neighbor_list = list(neighbors)

        if len(neighbor_list) != len(set(neighbor_list)):
            raise ValueError("Duplicate neighbors detected")

        if vertex in neighbor_list:
            raise ValueError("Self-loops are not allowed")

        normalized[vertex] = neighbor_list

    for vertex, neighbors in normalized.items():
        for neighbor in neighbors:
            if neighbor not in normalized:
                raise ValueError("Neighbor not present in graph")

            if vertex not in normalized[neighbor]:
                raise ValueError("Graph must be undirected")

    return normalized


def _label_key(label: Hashable) -> tuple:
    label_type = type(label)

    return (
        label_type.__module__,
        label_type.__qualname__,
        repr(label)
    )


def initialize_colors(
    graph: Graph,
    labels: Mapping[Hashable, Hashable] | None = None
) -> Colors:

    return _initialize_graphs([validate_graph(graph)], [labels])[0]


def _initialize_graphs(
    graphs: Sequence[Graph],
    labels: Sequence[Mapping[Hashable, Hashable] | None],
) -> list[Colors]:
    for graph, graph_labels in zip(graphs, labels):
        if graph_labels is not None and set(graph_labels) != set(graph):
            raise ValueError("Labels must cover every vertex exactly")

    unique_labels = sorted({
        label
        for graph_labels in labels
        if graph_labels is not None
        for label in graph_labels.values()
    }, key=_label_key)
    label_to_color = {label: index for index, label in enumerate(unique_labels)}
    unlabeled_color = len(label_to_color)

    return [
        {
            vertex: unlabeled_color if graph_labels is None
            else label_to_color[graph_labels[vertex]]
            for vertex in graph
        }
        for graph, graph_labels in zip(graphs, labels)
    ]


def refine_graphs(
    graphs: Sequence[Graph],
    colors: Sequence[Colors]
) -> list[Colors]:

    if len(graphs) != len(colors):
        raise ValueError("Each graph must have a color mapping")

    normalized_graphs = [
        validate_graph(graph)
        for graph in graphs
    ]

    return _refine_normalized_graphs(normalized_graphs, colors)


def _refine_normalized_graphs(
    graphs: Sequence[Graph],
    colors: Sequence[Colors],
) -> list[Colors]:
    signatures = []

    for graph, graph_colors in zip(graphs, colors):

        if set(graph_colors) != set(graph):
            raise ValueError("Colors must cover every graph vertex")

        graph_signatures = {}

        for vertex, neighbors in graph.items():

            neighbor_colors = sorted(
                graph_colors[neighbor]
                for neighbor in neighbors
            )

            signature = (
                graph_colors[vertex],
                tuple(neighbor_colors)
            )

            graph_signatures[vertex] = signature

        signatures.append(graph_signatures)

    unique_signatures = sorted({
        signature
        for graph_signatures in signatures
        for signature in graph_signatures.values()
    })

    signature_to_color = {
        signature: index
        for index, signature in enumerate(unique_signatures)
    }

    new_colors = []

    for graph_signatures in signatures:

        graph_colors = {
            vertex: signature_to_color[signature]
            for vertex, signature in graph_signatures.items()
        }

        new_colors.append(graph_colors)

    return new_colors


def color_histogram(colors: Colors) -> dict[int, int]:
    histogram = {}

    for color in colors.values():
        histogram[color] = histogram.get(color, 0) + 1

    return histogram


def is_distinguished(
    colors_g: Colors,
    colors_h: Colors
) -> bool:

    return color_histogram(colors_g) != color_histogram(colors_h)



def compare_graphs(
    g: Graph,
    h: Graph,
    labels_g: Mapping[Hashable, Hashable] | None = None,
    labels_h: Mapping[Hashable, Hashable] | None = None,
    max_iterations: int | None = None,
) -> dict[str, str | int | None]:
    """Compare two graphs with 1-WL. Iteration zero is the initial colouring."""
    if max_iterations is not None and max_iterations < 0:
        raise ValueError("max_iterations must be non-negative")

    graphs = [validate_graph(g), validate_graph(h)]
    colors_g, colors_h = _initialize_graphs(graphs, [labels_g, labels_h])
    iteration = 0
    color_count = len(set(colors_g.values()) | set(colors_h.values()))

    while True:
        if is_distinguished(colors_g, colors_h):
            return {"status": "distinguished", "distinguishing_iteration": iteration}

        if max_iterations is not None and iteration >= max_iterations:
            return {"status": "inconclusive", "distinguishing_iteration": None}

        colors_g, colors_h = _refine_normalized_graphs(graphs, [colors_g, colors_h])
        iteration += 1
        new_color_count = len(set(colors_g.values()) | set(colors_h.values()))

        # Signatures include the old colour, so refinement can split classes
        # but cannot merge them. Equal joint counts imply a stable partition.
        if new_color_count == color_count:
            return {"status": "indistinguishable", "distinguishing_iteration": None}

        color_count = new_color_count
