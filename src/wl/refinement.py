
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

    graph = validate_graph(graph)

    if labels is None:
        return {vertex: 0 for vertex in graph}

    if set(labels) != set(graph):
        raise ValueError("Labels must cover every vertex exactly")

    unique_labels = sorted(
        set(labels.values()),
        key=_label_key
    )

    label_to_color = {
        label: index
        for index, label in enumerate(unique_labels)
    }

    return {
        vertex: label_to_color[labels[vertex]]
        for vertex in graph
    }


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

    signatures = []

    for graph, graph_colors in zip(normalized_graphs, colors):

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
