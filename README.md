# What a graph network can count

[Read the research paper (PDF)](graph-expressivity.pdf) · [LaTeX source](graph-expressivity.tex) · [Per-seed measurements](results/pair_results.csv)

Can a graph neural network tell a hexagon from two separate triangles? Every vertex has two neighbours, and every vertex starts with the same feature. In this setting neither 1-WL, GCN nor GIN can tell the graphs apart. Changing the second graph to a three-regular graph gives a more interesting split: 1-WL and GIN retain the degree difference, but this normalized GCN loses it.

| Six-vertex pair | First distinguishing 1-WL round | GCN successful fits | GIN successful fits |
| --- | --- | ---: | ---: |
| Path vs star | 1 | 5/5 | 5/5 |
| Cycle vs two triangles | None at convergence | 0/5 | 0/5 |
| Cycle vs complete bipartite graph K₃,₃ | 1 | 0/5 | 5/5 |

A successful fit means both graphs received their assigned labels after training. Each seed fits a fresh model to one pair. The 20 random reorderings per graph check invariance; they do not test generalization to new structures. [The experiment report](results/README.md) includes the raw accuracy averages and explains why nearly tied logits can make them misleading.

![Loss curves and per-seed fit accuracy on the three pairs](results/expressivity.png)

## Reproduce the results

From the repository root, in a Python environment with pip:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.run_experiments --output reproduced
```

The last command runs 30 CPU fits: two models, three pairs, five seeds. Each model takes 300 Adam updates with learning rate 0.01, three layers of width 16 and sum readout. [config.json](results/config.json) records the versions used. Use `--help` to change the settings. To rebuild the paper, run `pdflatex graph-expressivity.tex` from the repository root with a LaTeX installation.

## Follow one example through the code

1. [refinement.py](src/wl/refinement.py) assigns colours jointly across a pair and compares histograms until a difference or a stable partition appears.
2. [gnn.py](src/gnn.py) converts each graph to an adjacency matrix and all-one features. The GCN normalizes by degree; the GIN sums neighbour features before a learned map. Both concatenate graph readouts from every depth.
3. [run_experiments.py](experiments/run_experiments.py) defines the graphs, fits the models and exports [loss histories](results/loss_curves.csv), embedding gaps and [sum/mean/max examples](results/aggregation.csv).
4. [The tests](tests/) check the updates against hand calculations, relabel vertices, batch graphs together, and check the predicted collisions.

The experiments use dense matrices because these graphs fit on a sheet of paper. They illustrate known expressivity results; they do not rank models on a real-world dataset. The two underlying architectures are described by [Kipf and Welling](https://arxiv.org/abs/1609.02907) and [Xu et al.](https://arxiv.org/abs/1810.00826).
