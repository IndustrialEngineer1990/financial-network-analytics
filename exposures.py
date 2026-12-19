"""Weighted peer networks for a single point-in-time cross-section.

This small-sample implementation adapts the five research graph rules.
It takes ready-to-use inputs, with synthetic embeddings and topic profiles in
the demo. It does not train text models, resolve filing dates or tune graphs.
All pairwise arrays are dense until edge selection, so memory is O(n²).
"""

from dataclasses import dataclass
from math import log

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist, squareform

CHANNELS = ("asset", "sales", "sic", "mda", "risk")
SIC_LEVELS = (0.15, 0.35, 0.70, 1.0)
K_GRID = (5, 10, 15, 20, 30, 40)
SIZE_CAPS = (1.5, 2.0, 3.0, 4.0)


@dataclass(frozen=True)
class CandidateBank:
    """Each upper-triangle pair is stored once, with its admission criteria."""

    firms: tuple[str, ...]
    source: np.ndarray
    target: np.ndarray
    weight: np.ndarray
    mutual_k_min: np.ndarray
    gap: np.ndarray

    def select(self, *, k=5, max_gap=np.inf, min_weight=0.0):
        """Return raw edge similarities, before normalization for centrality."""
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        if not max_gap >= 0 or not 0 <= min_weight <= 1:
            raise ValueError("Invalid gap cap or similarity floor")
        keep = (
            (self.mutual_k_min <= k)
            & (self.gap <= max_gap + 1e-12)
            & (self.weight >= min_weight - 1e-12)
        )
        n = len(self.firms)
        upper = csr_matrix(
            (self.weight[keep], (self.source[keep], self.target[keep])), shape=(n, n)
        )
        return upper + upper.T


def _mutual_bank(firms, distance, similarity):
    """Take the larger directed rank. Sorting firms upstream breaks ties by ID."""
    n = len(firms)
    np.fill_diagonal(distance, np.inf)
    order = np.argsort(distance, axis=1, kind="stable")
    ranks = np.empty_like(order)
    ranks[np.arange(n)[:, None], order] = np.arange(1, n + 1)
    i, j = np.nonzero(np.triu(similarity > 0, k=1))
    return CandidateBank(
        firms, i, j, similarity[i, j],
        np.maximum(ranks[i, j], ranks[j, i]), distance[i, j]
    )


def _sic_bank(firms, codes):
    """Nested SIC prefixes determine edge weights without a neighbor cap."""
    i, j = np.triu_indices(len(firms), k=1)
    weights = np.zeros(len(i))
    for digits, value in enumerate(SIC_LEVELS, start=1):
        prefix = np.array([code[:digits] for code in codes])
        weights[prefix[i] == prefix[j]] = value
    valid = weights > 0
    zeros = np.zeros(valid.sum(), dtype=int)
    return CandidateBank(firms, i[valid], j[valid], weights[valid], zeros, zeros)


def _text_bank(firms, vectors, channel):
    if not firms:
        return _mutual_bank(firms, np.empty((0, 0)), np.empty((0, 0)))
    x = np.asarray(vectors.tolist(), dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError(f"{channel} requires equally sized, finite vectors")
    if channel == "mda":
        if (np.linalg.norm(x, axis=1) == 0).any():
            raise ValueError("Use None for unavailable MD&A embeddings")
        distance = squareform(pdist(x, metric="cosine"))
        similarity = np.clip(1 - distance, 0, 1)
        similarity[similarity < 0.50 - 1e-12] = 0
    else:
        if (x < 0).any() or not np.allclose(x.sum(axis=1), 1.0):
            raise ValueError("Risk topics must be probability vectors")
        # SciPy returns sqrt(JSD in nats). Use divergence in bits for the prior.
        d = pdist(x, metric="jensenshannon")
        distance = squareform(np.clip(d**2 / log(2), 0, 1))
        similarity = 1 - distance
    return _mutual_bank(firms, distance, similarity)


def candidate_banks(snapshot: pd.DataFrame) -> dict[str, CandidateBank]:
    """Compute reusable pairs for each channel, independent of forecasting labels.

    Supply one row per firm, positive total assets in USD, trailing four-quarter
    sales in USD (zero and negative values allowed), four-digit SIC strings,
    MD&A vectors and Risk Factors topic distributions. Use nulls for unavailable
    observations. Pass original point-in-time exposures, before model imputation.
    """
    if "origin" in snapshot and (snapshot.origin.isna().any() or snapshot.origin.nunique() > 1):
        raise ValueError("Build one origin at a time")
    ids = snapshot["firm"]
    if not ids.is_unique or not all(isinstance(s, str) and s.strip() for s in ids):
        raise ValueError("Expected unique, non-empty string firm IDs")
    frame = snapshot.set_index("firm").sort_index()
    banks = {}
    for channel in CHANNELS:
        col = "assets" if channel == "asset" else channel
        values = frame[col].dropna()
        if channel == "asset":
            values = values[values > 0]
        firms = tuple(values.index)
        if channel in ("asset", "sales"):
            x = values.to_numpy(dtype=float)
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite {channel} exposure")
            z = np.log(x) if channel == "asset" else np.arcsinh(x / 1_000_000)
            gap = np.abs(z[:, None] - z)
            banks[channel] = _mutual_bank(firms, gap, np.exp(-gap))
        elif channel == "sic":
            if not all(isinstance(s, str) and len(s) == 4 and s.isdigit() for s in values):
                raise ValueError("Use four-digit SIC strings or nulls")
            banks[channel] = _sic_bank(firms, values)
        else:
            banks[channel] = _text_bank(firms, values, channel)
    return banks


def build_banks(
    snapshot: pd.DataFrame, *, k=15, sic_threshold=0.70,
    asset_ratio_cap=2.0, sales_gap_cap=log(2.0),
) -> dict[str, tuple[list[str], csr_matrix]]:
    """Select one illustrative topology per channel. Return active IDs and CSR.

    Missing firms are absent from that channel. A zero row is a genuine
    isolate. The demo fixes parameters in advance. To apply distinct k values
    to separate channels use candidate_banks(snapshot)[name].select(...).
    """
    if sic_threshold not in SIC_LEVELS:
        raise ValueError(f"SIC threshold must be one of {SIC_LEVELS}")
    if not asset_ratio_cap >= 1:
        raise ValueError("Asset ratio cap must be at least 1")
    params = {
        "asset": dict(k=k, max_gap=log(asset_ratio_cap)),
        "sales": dict(k=k, max_gap=sales_gap_cap),
        "sic": dict(min_weight=sic_threshold),
        "mda": dict(k=k),
        "risk": dict(k=k),
    }
    return {
        name: (list(bank.firms), bank.select(**params[name]))
        for name, bank in candidate_banks(snapshot).items()
    }


def topology_grid(banks: dict[str, CandidateBank]):
    """Yield the 64 original single-channel candidates, one graph at a time.

    This enumerates graph configurations only. Any empirical selection would
    need a separate training-only procedure. The demo uses fixed parameters.
    """
    for name in ("asset", "sales"):
        for k in K_GRID:
            for cap in SIZE_CAPS:
                yield name, f"k{k}_gap_log{cap:g}", banks[name].select(k=k, max_gap=log(cap))
    for name in ("mda", "risk"):
        for k in K_GRID:
            yield name, f"k{k}", banks[name].select(k=k)
    for threshold in SIC_LEVELS:
        yield "sic", f"floor{threshold:g}", banks["sic"].select(min_weight=threshold)
