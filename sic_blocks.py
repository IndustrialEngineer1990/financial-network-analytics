"""SIC block calculation extracted from the CR3B implementation.

Each SIC prefix component forms a clique. Firms with identical codes
are exchangeable. The smaller symmetric matrix uses one row per unique
four-digit code. The demo checks this against explicit sparse edges.
The input must have a zero-based RangeIndex and columns cik and sic4.
"""

import math

import numpy as np
import pandas as pd


class StageError(ValueError):
    """Invalid graph specification."""


def hierarchy_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if a[:3] == b[:3]:
        return 0.7
    if a[:2] == b[:2]:
        return 0.35
    if a[:1] == b[:1]:
        return 0.15
    return 0.0


def canonical_sic_threshold(v: float) -> float:
    for x in (1.0, 0.7, 0.35, 0.15):
        if abs(float(v) - x) <= 5e-06:
            return x
    raise StageError(f'Unexpected SIC threshold {v}')


def sic_centrality_from_nodes(node_df: pd.DataFrame, threshold: float, max_prior: float):
    # Each connected component is a clique at the chosen prefix level.
    t = canonical_sic_threshold(threshold)
    L = {
        1.0: 4,
        0.7: 3,
        0.35: 2,
        0.15: 1,
    }[t]
    if 'sic4' not in node_df.columns:
        raise StageError('SIC node map lacks sic4')
    sic4 = node_df['sic4'].astype(str).str.strip()
    if not sic4.str.fullmatch('\\d{4}').all():
        raise StageError('SIC active node map contains invalid sic4')
    ciks = node_df['cik'].astype(str).tolist()
    n = len(ciks)
    denom = n - 1 if n > 1 else 0
    degree = np.zeros(n)
    clustering = np.zeros(n)
    eigen = np.zeros(n)
    rawdeg = np.zeros(n, dtype=np.int64)
    comp_key = sic4.str[:L]
    comp_count = 0
    largest = 0
    for key, idxs in node_df.groupby(comp_key, sort=True).groups.items():
        idx = np.asarray(list(idxs), dtype=np.int64)
        N = len(idx)
        comp_count += 1
        largest = max(largest, N)
        rawdeg[idx] = N - 1
        if N == 1:
            continue
        codes = sic4.iloc[idx].to_numpy()
        uniq, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
        G = len(uniq)
        W = np.empty((G, G), dtype=float)
        for a in range(G):
            for b in range(a, G):
                w = hierarchy_similarity(str(uniq[a]), str(uniq[b]))
                if w + 1e-12 < t:
                    raise StageError('SIC block contains below-threshold relation')
                W[a, b] = W[b, a] = w / float(max_prior)
        if (W <= 0).any() or (W > 1 + 1e-10).any():
            raise StageError('Normalized SIC weights invalid')
        R = np.cbrt(W)
        # Identical SIC codes have identical clustering coefficients.
        c_leaf = np.zeros(G, dtype=float)
        for g in range(G):
            m = counts.astype(float).copy()
            m[g] -= 1.0
            d = N - 1
            if d < 2:
                c_leaf[g] = 0.0
                continue
            a = m * R[g, :]
            tri = float(a @ (R @ a) - np.sum(m * R[g, :] ** 2))
            c_leaf[g] = tri / (d * (d - 1))
        clustering[idx] = c_leaf[inv]
        # Solve the smaller symmetric eigenproblem on code groups.
        Q = np.zeros((G, G), dtype=float)
        for g in range(G):
            Q[g, g] = (counts[g] - 1) * W[g, g]
            for h in range(g + 1, G):
                val = math.sqrt(float(counts[g] * counts[h])) * W[g, h]
                Q[g, h] = Q[h, g] = val
        vals, vecs = np.linalg.eigh(Q)
        y = np.abs(vecs[:, -1])
        yn = float(np.linalg.norm(y))
        if not np.isfinite(yn) or yn <= 0:
            raise StageError('SIC quotient eigenvector invalid')
        y /= yn
        leaf_node_value = y / np.sqrt(counts.astype(float))
        eigen[idx] = leaf_node_value[inv]
    degree = np.zeros(n) if denom == 0 else rawdeg.astype(float) / float(denom)
    out = pd.DataFrame({
        'cik': ciks,
        'degree_centrality': degree,
        'weighted_clustering_coefficient': clustering,
        'componentwise_weighted_eigenvector_centrality': eigen,
        'true_isolate_flag': rawdeg == 0,
    })
    diagnostics = {
        'node_count': n,
        'edge_count': int(rawdeg.sum() // 2),
        'isolated_node_count': int((rawdeg == 0).sum()),
        'connected_component_count': int(comp_count),
        'largest_component_node_count': int(largest),
        'largest_component_node_share': float(largest / n) if n else 0.0,
        'maximum_degree': int(rawdeg.max()) if n else 0,
        'mean_degree': float(rawdeg.mean()) if n else 0.0,
        'degree_denominator': int(denom),
        'eigenvector_fallback_component_count': 0,
        'eigenvector_max_power_iterations': 0,
        'sic_block_analytic_exact': True,
    }
    return (out, diagnostics)
