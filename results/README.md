# Controlled expressivity experiments

These are two-graph fitting diagnostics, not a dataset-generalization benchmark.
All graphs have six vertices and identical scalar-one node features. No node IDs,
degree features, positional encodings, dropout or normalization layers are used.
Both models pool every depth (including input) and concatenate the readouts.

Configuration: 3 layers, hidden width 16, 300 Adam updates,
learning rate 0.01, sum readout, seeds [0, 1, 2, 3, 4].

| Graph pair | 1-WL | Model | Mean fit accuracy | Mean final loss |
| --- | --- | --- | --- | --- |
| path6_vs_star6 | distinguished | GCN | 100.0% | 0.000216 |
| path6_vs_star6 | distinguished | GIN | 100.0% | 0.000017 |
| cycle6_vs_two_triangles | indistinguishable | GCN | 50.0% | 0.693147 |
| cycle6_vs_two_triangles | indistinguishable | GIN | 40.0% | 0.693147 |
| cycle6_vs_k33 | distinguished | GCN | 50.0% | 0.693147 |
| cycle6_vs_k33 | distinguished | GIN | 100.0% | 0.000037 |

## Interpretation

- C6 and two triangles are 1-WL-equivalent with uniform initial labels. Both architectures
  receive mathematically identical representations under this feature/readout setup.
  Failing to fit their opposite labels is an architectural limitation, not missing training.
  Near tied logits, floating-point roundoff can change argmax and even give below-50%
  raw fit accuracy. The loss near ln(2) and near-zero embedding distance identify the collision.
- C6 and K3,3 have different degrees, so 1-WL distinguishes them in one round.
  A symmetrically normalized GCN maps constant features identically on each regular graph,
  regardless of its degree. Equal graph sizes preserve that collision at sum readout.
  GIN can retain the degree-dependent sums. Its actual optimization outcome is reported above.
- Path versus star is a positive control. Separation in one finite training run is not a proof
  that either architecture can realize every distinction available to 1-WL.
- Sum preserves multiplicity in the first aggregation example, but is not universally injective:
  the second example has equal scalar sums. GIN's theoretical result requires suitable
  injective feature/aggregation/readout functions and sufficient representational capacity.
- Different seeds expose optimization variation. Permutation accuracy checks relabelings of
  the fitted structures only. It does not measure generalization to unseen graph structures.
- Small floating-point permutation differences are expected from summation order.
- GIN and GCN have different parameter counts; counts are included in the CSV. This is
  a structural demonstration, not a parameter-matched accuracy competition.

## Files

- `aggregation.csv`: raw sum/mean/max counterexamples.
- `pair_results.csv`: every model, seed, embedding distance and fitting result.
- `loss_curves.csv`: loss before training and after every update.
- `expressivity.png`: learning curves and seed-level fitting outcomes.
- `config.json`: command configuration and software versions.
