# Weisfeiler–Leman Expressivity and Graph Neural Networks

A from-scratch 1-WL implementation and small PyTorch experiments studying what message-passing networks can distinguish. The aim is to separate architectural limitations from training failures, using controlled graph pairs with identical node features.

## What is implemented

- Deterministic 1-WL refinement, shared colour assignment and graph comparison, including iteration-limit handling.
- Dense GCN and GIN layers without a graph-learning framework.
- Sum, mean and max neighbourhood aggregation and graph readout.
- Graph batching, graph classification, training and permutation-invariance checks.
- Three graph-pair experiments across five random seeds, with raw data and plots.
- 31 tests covering refinement, layer equations, isolated vertices, batching, invariance, collisions and gradients.

## Mathematical foundation

1-WL refines a vertex colour using its previous colour and the multiset of its neighbours' colours:

$$c_v^{(k+1)}=\operatorname{ENC}\left(c_v^{(k)},\{\!\{c_u^{(k)}:u\in N(v)\}\!\}\right).$$

Both graphs share one colour mapping at initialization and every refinement round. A different colour histogram certifies a distinction; a stable matching histogram does not certify isomorphism. Reaching the iteration limit before either outcome returns `inconclusive`.

The GCN layer uses symmetric normalization with self-loops:

$$H^{(k+1)}=\operatorname{ReLU}\left(\widetilde D^{-1/2}(A+I)\widetilde D^{-1/2}H^{(k)}W_k+b_k\right).$$

The GIN layer uses a trainable epsilon and a two-layer MLP:

$$h_v^{(k+1)}=\operatorname{ReLU}\left(\operatorname{MLP}_k\left((1+\epsilon_k)h_v^{(k)}+\sum_{u\in N(v)}h_u^{(k)}\right)\right).$$

For both models, graph readouts from the input and every layer are concatenated before a linear classifier. All experiment nodes start with the scalar feature 1. Node IDs and degree features are excluded.

## Run locally

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.run_experiments
```

On Windows, activate with `.venv\Scripts\activate`. The experiment runs on CPU. The committed run used Python 3.12.14 and PyTorch 2.5.1+cpu; full versions are recorded in [results/config.json](results/config.json).

The default experiment uses three layers, width 16, 300 Adam updates, learning rate 0.01, sum readout and seeds 0–4. It writes CSV files, a configuration snapshot, a results explanation and a plot to `results/`.

To inspect another graph readout without overwriting the committed results:

```bash
python -m experiments.run_experiments --readout mean --output results_mean
python -m experiments.run_experiments --readout max --output results_max
```

## Results

These are two-graph fitting diagnostics, with one graph per class in each pair. Relabelings check invariance; they are not an independent test set of new structures.

| Graph pair | 1-WL | GCN mean fit accuracy | GIN mean fit accuracy |
| --- | --- | --- | --- |
| Path on 6 vertices vs star on 6 vertices | Distinguishes | 100% | 100% |
| C6 vs two disjoint triangles | Cannot distinguish | 50% | 40% |
| C6 vs K3,3 | Distinguishes | 50% | 100% |

Means are over all five seeds, without discarding unsuccessful runs. For C6 versus two triangles, both losses remain at approximately ln(2). The 40% raw GIN accuracy comes from an argmax instability at nearly tied logits in one seed; it is not meaningful evidence of learning a reverse distinction. See the embedding distances and losses in the raw results.

![Learning curves and seed-level fitting outcomes](results/expressivity.png)

C6 and two triangles are both 2-regular with six vertices. Uniform initial features remain identical under 1-WL and these message-passing models, despite the graphs being non-isomorphic. Increasing training time cannot resolve that mathematical collision.

C6 and K3,3 have different degrees, so 1-WL separates them immediately. Symmetric GCN normalization maps constant features identically on regular graphs, regardless of degree; equal graph sizes then give matching graph readouts. GIN can retain the degree-dependent neighbour sums and fitted this pair in every recorded seed.

The aggregation examples also show why raw sum is not universally injective: it separates [1,1] from [1], but [1,3] and [2,2] have equal sums. GIN's theoretical expressivity result depends on appropriate injective functions and sufficient capacity. A finite trained GIN is not guaranteed to reproduce every 1-WL distinction.

See [the experiment report](results/README.md), [per-seed measurements](results/pair_results.csv), [complete loss histories](results/loss_curves.csv) and [aggregation examples](results/aggregation.csv).

## Files

| Path | Purpose |
| --- | --- |
| `src/wl/refinement.py` | Validation, refinement and graph comparison |
| `src/gnn.py` | Tensor conversion, batching, aggregation, readout, GCN and GIN |
| `experiments/run_experiments.py` | Graph pairs, training, invariance checks and exports |
| `tests/test_wl.py` | Original 1-WL checks |
| `tests/test_gnn.py` | Model correctness and structural checks |
| `results/` | Reproducible configuration, measurements and figure |

Dense adjacency matrices keep the code readable for these tiny examples and are not intended for large graphs. The models have different parameter counts, reported in the CSV; this is not a parameter-matched benchmark. Floating-point summation introduces small numerical differences under permutations. The experiments do not establish performance on real-world datasets or generalization to unseen graphs.

## Project status

The original implementation scope is complete: 1-WL, GCN, GIN, aggregation comparisons, controlled experiments and analysis. Possible later extensions include higher-order WL, structural features, and a separate study of belief propagation and tensor-network methods.

## References

- Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907).
- Xu et al., [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826).
