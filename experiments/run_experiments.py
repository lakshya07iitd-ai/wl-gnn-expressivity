"""Reproduce local aggregation collisions, graph embeddings and pair fitting.

Run from the repository root: python -m experiments.run_experiments
"""

import argparse
import csv
import json
import platform
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src.gnn import GraphClassifier, aggregate, batch_graphs, graph_tensors
from src.wl.refinement import compare_graphs


def path_graph(n):
    return {i: [j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)}


def cycle_graph(n):
    return {i: [(i - 1) % n, (i + 1) % n] for i in range(n)}


def graph_pairs():
    cycle = cycle_graph(6)
    triangles = {i: [j for j in range(6) if j != i and j // 3 == i // 3] for i in range(6)}
    star = {0: list(range(1, 6)), **{i: [0] for i in range(1, 6)}}
    bipartite = {i: [j for j in range(6) if (i < 3) != (j < 3)] for i in range(6)}
    return {
        "path6_vs_star6": (path_graph(6), star),
        "cycle6_vs_two_triangles": (cycle, triangles),
        "cycle6_vs_k33": (cycle, bipartite),
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregation_experiment():
    examples = {
        "multiplicity": ([1.0, 1.0], [1.0]),
        "same_sum_different_values": ([1.0, 3.0], [2.0, 2.0]),
    }
    rows = []
    for name, (left, right) in examples.items():
        for operation in ("sum", "mean", "max"):

            def reduce(values):
                x = torch.tensor(values).reshape(-1, 1)
                a = torch.ones((1, len(values)))
                return aggregate(a, x, operation)[0, 0].item()

            a, b = reduce(left), reduce(right)
            rows.append(
                {
                    "case": name,
                    "operation": operation,
                    "left": a,
                    "right": b,
                    "separates": a != b,
                }
            )
    return rows


def fit_pair(pair, architecture, seed, args):
    set_seed(seed)
    model = GraphClassifier(architecture, args.hidden_dim, args.layers, args.readout)
    tensors = [graph_tensors(g) for g in pair]
    adjacency, features, membership = batch_graphs(tensors)
    labels = torch.tensor([0, 1])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        embedding = model.embed(adjacency, features, membership)
        initial_distance = torch.linalg.vector_norm(embedding[0] - embedding[1]).item()
    history = []
    for epoch in range(args.epochs + 1):
        logits = model(adjacency, features, membership)
        loss = loss_fn(logits, labels)
        history.append(loss.item())
        if epoch < args.epochs:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(adjacency, features, membership)
        embedding = model.embed(adjacency, features, membership)
        accuracy = (logits.argmax(1) == labels).float().mean().item()
        final_distance = torch.linalg.vector_norm(embedding[0] - embedding[1]).item()
        generator = torch.Generator().manual_seed(seed + 10000)
        permuted, permutation_labels = [], []
        for label, (a, x) in enumerate(tensors):
            for _ in range(20):
                p = torch.randperm(len(x), generator=generator)
                permuted.append((a[p][:, p], x[p]))
                permutation_labels.append(label)
        ap, xp, bp = batch_graphs(permuted)
        perm_logits = model(ap, xp, bp)
        expected = torch.tensor(permutation_labels)
        perm_accuracy = (perm_logits.argmax(1) == expected).float().mean().item()
        reference = logits[expected]
        permutation_error = (perm_logits - reference).abs().max().item()
    return {
        "seed": seed,
        "architecture": architecture,
        "parameters": sum(p.numel() for p in model.parameters()),
        "initial_embedding_distance": initial_distance,
        "final_embedding_distance": final_distance,
        "initial_loss": history[0],
        "final_loss": history[-1],
        "fit_accuracy": accuracy,
        "permutation_accuracy": perm_accuracy,
        "max_permutation_logit_error": permutation_error,
    }, history


def summarize(results, args):
    lines = [
        "# Controlled expressivity experiments",
        "",
        "These are two-graph fitting diagnostics, not a dataset-generalization benchmark.",
        "All graphs have six vertices and identical scalar-one node features. No node IDs,",
        "degree features, positional encodings, dropout or normalization layers are used.",
        "Both models pool every depth (including input) and concatenate the readouts.",
        "",
        f"Configuration: {args.layers} layers, hidden width {args.hidden_dim}, {args.epochs} Adam updates,",
        f"learning rate {args.lr}, {args.readout} readout, seeds {args.seeds}.",
        "",
        "| Graph pair | 1-WL | Model | Mean fit accuracy | Mean final loss |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in graph_pairs():
        for architecture in ("gcn", "gin"):
            group = [
                r for r in results if r["pair"] == name and r["architecture"] == architecture
            ]
            acc = np.mean([r["fit_accuracy"] for r in group])
            loss = np.mean([r["final_loss"] for r in group])
            lines.append(
                f"| {name} | {group[0]['wl_status']} | {architecture.upper()} | {acc:.1%} | {loss:.6f} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "- C6 and two triangles are 1-WL-equivalent with uniform initial labels. Both architectures",
        "  receive mathematically identical representations under this feature/readout setup.",
        "  Failing to fit their opposite labels is an architectural limitation, not missing training.",
        "  Near tied logits, floating-point roundoff can change argmax and even give below-50%",
        "  raw fit accuracy. The loss near ln(2) and near-zero embedding distance identify the collision.",
        "- C6 and K3,3 have different degrees, so 1-WL distinguishes them in one round.",
        "  A symmetrically normalized GCN maps constant features identically on each regular graph,",
        "  regardless of its degree. Equal graph sizes preserve that collision at sum readout.",
        "  GIN can retain the degree-dependent sums. Its actual optimization outcome is reported above.",
        "- Path versus star is a positive control. Separation in one finite training run is not a proof",
        "  that either architecture can realize every distinction available to 1-WL.",
        "- Sum preserves multiplicity in the first aggregation example, but is not universally injective:",
        "  the second example has equal scalar sums. GIN's theoretical result requires suitable",
        "  injective feature/aggregation/readout functions and sufficient representational capacity.",
        "- Different seeds expose optimization variation. Permutation accuracy checks relabelings of",
        "  the fitted structures only. It does not measure generalization to unseen graph structures.",
        "- Small floating-point permutation differences are expected from summation order.",
        "- GIN and GCN have different parameter counts; counts are included in the CSV. This is",
        "  a structural demonstration, not a parameter-matched accuracy competition.",
        "",
        "## Files",
        "",
        "- `aggregation.csv`: raw sum/mean/max counterexamples.",
        "- `pair_results.csv`: every model, seed, embedding distance and fitting result.",
        "- `loss_curves.csv`: loss before training and after every update.",
        "- `expressivity.png`: learning curves and seed-level fitting outcomes.",
        "- `config.json`: command configuration and software versions.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--readout", choices=["sum", "mean", "max"], default="sum")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.epochs, args.hidden_dim, args.layers) < 1 or args.lr <= 0:
        parser.error("epochs, hidden-dim, layers and lr must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    results, curve_rows, histories = [], [], {}
    pairs = graph_pairs()
    for name, pair in pairs.items():
        wl = compare_graphs(*pair)
        for architecture in ("gcn", "gin"):
            for seed in args.seeds:
                row, history = fit_pair(pair, architecture, seed, args)
                row = {
                    "pair": name,
                    "wl_status": wl["status"],
                    "wl_iteration": wl["distinguishing_iteration"],
                    **row,
                }
                results.append(row)
                histories[name, architecture, seed] = history
                curve_rows.extend(
                    {
                        "pair": name,
                        "architecture": architecture,
                        "seed": seed,
                        "epoch": e,
                        "loss": loss,
                    }
                    for e, loss in enumerate(history)
                )
                print(
                    f"{name:28s} {architecture} seed={seed} fit={row['fit_accuracy']:.0%} loss={row['final_loss']:.6f}",
                    flush=True,
                )
    write_csv(args.output / "aggregation.csv", aggregation_experiment())
    write_csv(args.output / "pair_results.csv", results)
    write_csv(args.output / "loss_curves.csv", curve_rows)
    config = {
        **vars(args),
        "output": str(args.output),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "README.md").write_text(summarize(results, args))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    colors = {"gcn": "#3269ad", "gin": "#cd7027"}
    for col, name in enumerate(pairs):
        for position, architecture in enumerate(("gcn", "gin")):
            curves = np.array([histories[name, architecture, s] for s in args.seeds])
            mean, std = curves.mean(0), curves.std(0)
            epochs = np.arange(len(mean))
            axes[0, col].plot(
                epochs, mean, label=architecture.upper(), color=colors[architecture]
            )
            axes[0, col].fill_between(
                epochs, mean - std, mean + std, color=colors[architecture], alpha=0.15
            )
            accuracies = [
                r["fit_accuracy"]
                for r in results
                if r["pair"] == name and r["architecture"] == architecture
            ]
            axes[1, col].bar(
                position, np.mean(accuracies), color=colors[architecture], alpha=0.65
            )
            offsets = np.linspace(-0.12, 0.12, len(accuracies))
            axes[1, col].scatter(
                position + offsets, accuracies, color="black", s=16, zorder=3
            )
        axes[0, col].set(
            title=name.replace("_", " "), xlabel="Adam updates", ylabel="Cross-entropy"
        )
        axes[0, col].axhline(np.log(2), color="gray", ls="--", lw=0.8, label="ln(2)")
        axes[0, col].legend(fontsize=8)
        axes[1, col].set(
            xticks=[0, 1], xticklabels=["GCN", "GIN"], ylim=(0, 1.1), ylabel="Fit accuracy"
        )
    fig.suptitle(
        "Constant-feature graph diagnostics: means across seeds; dots show individual seeds"
    )
    fig.savefig(args.output / "expressivity.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
