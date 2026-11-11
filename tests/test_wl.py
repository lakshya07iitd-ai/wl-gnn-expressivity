
import pytest

from src.wl.refinement import (
    validate_graph,
    initialize_colors,
    refine_graphs,
    color_histogram,
    is_distinguished,
    compare_graphs,
)


def make_path():
    return {
        0: [1],
        1: [0, 2],
        2: [1],
    }


def make_cycle_6():
    return {
        0: [1, 5],
        1: [0, 2],
        2: [1, 3],
        3: [2, 4],
        4: [3, 5],
        5: [4, 0],
    }


def make_two_triangles():
    return {
        0: [1, 2],
        1: [0, 2],
        2: [0, 1],
        3: [4, 5],
        4: [3, 5],
        5: [3, 4],
    }


def test_graph_validation():
    assert len(validate_graph(make_path())) == 3


def test_invalid_graph():
    graph = {0: [1], 1: []}

    with pytest.raises(ValueError):
        validate_graph(graph)


def test_initial_colors():
    colors = initialize_colors(make_path())

    assert colors == {0: 0, 1: 0, 2: 0}


def test_labeled_initial_colors():
    labels = {0: "red", 1: "blue", 2: "red"}

    colors = initialize_colors(make_path(), labels)

    assert colors[0] == colors[2]
    assert colors[0] != colors[1]


def test_refinement_separates_center():
    graph = make_path()
    colors = initialize_colors(graph)

    refined = refine_graphs([graph], [colors])[0]

    assert refined[0] == refined[2]
    assert refined[0] != refined[1]

def test_shared_refinement():
    graph = make_path()

    colors = initialize_colors(graph)

    result = refine_graphs(
        [graph, graph],
        [colors, colors]
    )

    assert result[0] == result[1]


def test_histogram():
    colors = {0: 1, 1: 0, 2: 0, 3: 1, 4: 2}

    assert color_histogram(colors) == {0: 2, 1: 2, 2: 1}


def test_distinguishable():
    g = {0: 1, 1: 0, 2: 0}
    h = {0: 1, 1: 1, 2: 0}

    assert is_distinguished(g, h)


def test_matching_histograms():
    g = {0: 1, 1: 0, 2: 0}
    h = {0: 0, 1: 1, 2: 0}

    assert not is_distinguished(g, h)


def test_c6_vs_two_triangles():
    g = make_cycle_6()
    h = make_two_triangles()

    colors_g = initialize_colors(g)
    colors_h = initialize_colors(h)

    refined_g, refined_h = refine_graphs(
        [g, h],
        [colors_g, colors_h]
    )

    assert not is_distinguished(refined_g, refined_h)
    assert color_histogram(refined_g) == {0: 6}
    assert color_histogram(refined_h) == {0: 6}



def test_compare_distinguishable_graphs():
    g = make_path()
    h = {0: [], 1: [2], 2: [1]}

    assert compare_graphs(g, h) == {
        "status": "distinguished",
        "distinguishing_iteration": 1,
    }


def test_comparison_with_iteration_limit():
    g = make_path()
    h = {0: [1], 1: [0, 2], 2: [1]}

    assert compare_graphs(g, h, max_iterations=1) == {
        "status": "inconclusive",
        "distinguishing_iteration": None,
    }
    assert compare_graphs(g, h, max_iterations=2)["status"] == "indistinguishable"


def test_comparison_uses_shared_initial_labels():
    assert compare_graphs(
        {0: []}, {1: []}, labels_g={0: "red"}, labels_h={1: "blue"},
        max_iterations=0,
    ) == {"status": "distinguished", "distinguishing_iteration": 0}


def test_comparison_stabilizes_on_c6_vs_two_triangles():
    assert compare_graphs(make_cycle_6(), make_two_triangles()) == {
        "status": "indistinguishable",
        "distinguishing_iteration": None,
    }
