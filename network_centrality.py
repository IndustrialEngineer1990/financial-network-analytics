"""Network features for a quarterly snapshot of firm similarities.

Standalone adaptation of doctoral research code, prepared with AI assistance.
The example uses synthetic firms and edges only. Run with Python 3.10+
after installing numpy, scipy and pandas. No external data required.

Weights represent similarity in [0, 1]. Degree is normalized across the
full universe. Eigenvector scores are normalized separately within each
connected component and should not be ranked across components.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


def leading_vector(graph, tol=1e-10, max_iter=2000):
    """Power iteration for a connected, nonnegative graph with >= 2 nodes."""
    n = graph.shape[0]
    x = np.ones(n) / np.sqrt(n)
    for _ in range(max_iter):
        # The identity shift avoids oscillation on bipartite components.
        y = graph @ x + x
        y /= np.linalg.norm(y)
        if np.abs(y - x).sum() < n * tol:
            return y
        x = y
    _, vectors = eigsh(graph, k=1, which="LA", tol=tol, v0=x)
    return np.abs(vectors[:, 0])


def network_features(adjacency, firms):
    """Compute features for an undirected graph with no self-loops."""
    graph = csr_matrix(adjacency, dtype=float, copy=True)
    graph.sum_duplicates()
    graph.eliminate_zeros()
    n = len(firms)
    if graph.shape != (n, n) or len(set(firms)) != n:
        raise ValueError("Supply one unique firm ID per row and column.")
    if (graph != graph.T).nnz or graph.diagonal().any():
        raise ValueError("Expected symmetric weights and a zero diagonal.")
    if not np.all((graph.data > 0) & (graph.data <= 1)):
        raise ValueError("Similarity must be finite and within [0, 1].")

    degree = np.diff(graph.indptr).astype(np.int64)
    clustering = np.zeros(n)
    eigen = np.zeros(n)
    _, labels = connected_components(graph, directed=False)
    # Group once to avoid rescanning all nodes for every component.
    order = np.argsort(labels, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        if len(idx) < 2:
            continue
        sub = graph[idx][:, idx]
        eigen[idx] = leading_vector(sub)
        # Sum geometric means of incident triangle weights, counting
        # both orientations. Use the fixed unit similarity scale.
        root = sub.copy()
        root.data = np.cbrt(root.data)
        triangles = np.asarray((root @ root).multiply(root).sum(axis=1)).ravel()
        pairs = degree[idx] * (degree[idx] - 1)
        clustering[idx] = triangles / np.maximum(pairs, 1)

    return pd.DataFrame({
        "firm": firms,
        "component": labels,
        "degree_centrality": degree / max(n - 1, 1),
        "weighted_clustering": clustering,
        "component_eigenvector": eigen,
        "isolate": degree == 0,
    })


if __name__ == "__main__":
    # A triangle, a separate pair and an isolated firm.
    weights = np.zeros((6, 6))
    for i, j, w in [(0, 1, 0.8), (1, 2, 0.5), (2, 0, 0.25), (3, 4, 0.9)]:
        weights[i, j] = weights[j, i] = w
    result = network_features(weights, list("ABCDEF"))
    np.testing.assert_allclose(result.degree_centrality, [.4, .4, .4, .2, .2, 0])
    np.testing.assert_allclose(result.weighted_clustering, [np.cbrt(.1)] * 3 + [0] * 3)
    np.testing.assert_allclose(result.component_eigenvector[3:], [2**-0.5] * 2 + [0])
    assert result.loc[result.isolate, "firm"].tolist() == ["F"]
    print(result.round(4).to_string(index=False))
