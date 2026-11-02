# Weisfeiler–Leman Expressivity and Graph Neural Networks

This project investigates the expressive power of the 1-dimensional Weisfeiler–Leman (1-WL) graph isomorphism test and its connection to message-passing graph neural networks.

The objective is to understand how local neighbourhood information determines graph representations, where the 1-WL test fails, and how architectures such as GCN and GIN relate to these limitations.

## 1. Mathematical Foundation

The 1-WL algorithm iteratively refines vertex colours using the current colour of a vertex and the multiset of colours in its neighbourhood.

For a vertex \(v\), the refinement signature is

\[
s_{t+1}(v)=
\left(
c_t(v),
\{\!\{c_t(u):u\in N(v)\}\!\}
\right).
\]

Vertices with identical signatures receive identical new colours.

The implementation uses deterministic signatures instead of random hashing and preserves multiplicities in neighbourhood colour multisets.

## 2. Current Implementation

The initial implementation includes:

- Graph representation using adjacency dictionaries.
- Validation of simple undirected graphs.
- Initial colour assignment for labelled and unlabelled graphs.
- Signature construction and one-round colour refinement.
- Shared colour assignment across multiple graphs.
- Colour histograms and basic distinguishability checks.

## 3. Initial Graph Experiments

An important example studied in this project is

\[
C_6 \quad \text{versus} \quad C_3\cup C_3.
\]

These graphs are non-isomorphic but both are 2-regular and contain six vertices.

With identical initial vertex colours, 1-WL cannot distinguish them: every vertex receives the same colour throughout refinement.

This example illustrates an important limitation of local colour refinement.

## 4. Graph Neural Network Connection

The next stage investigates message-passing neural networks, focusing on:

- Graph Convolutional Networks (GCN).
- Graph Isomorphism Networks (GIN).
- Sum, mean and max aggregation.
- The relationship between message-passing expressivity and 1-WL.

## 5. Project Roadmap

1. Complete iterative 1-WL refinement and convergence detection.
2. Test distinguishable and indistinguishable graph pairs.
3. Implement GCN and GIN using PyTorch.
4. Conduct controlled expressivity experiments.
5. Analyse results, limitations and theoretical implications.

## 6. Technologies

Python, NumPy, NetworkX, PyTorch, Matplotlib and PyTest.

The 1-WL refinement algorithm is implemented from scratch.

