"""Descriptive checks on fixed predictions. No fitting or model selection."""

import numpy as np
import pandas as pd
from evaluation import FULL


def paired_resampling(oof, draws=1000, seed=42):
    """Two separate one-way cluster bootstraps of the same paired MAE gain.

    Weight every row equally, including when resampled clusters differ in size.
    These descriptive intervals do not account for model-selection uncertainty.
    """
    diff = (oof.base - oof.target).abs() - (oof[FULL] - oof.target).abs()
    if (oof.empty or oof.duplicated(["firm", "origin"]).any()
            or oof[["firm", "origin"]].isna().any().any() or not np.isfinite(diff).all()):
        raise ValueError("Complete matched forecast errors required")
    rng = np.random.default_rng(seed)
    rows = []
    for key in ["firm", "origin"]:
        agg = diff.groupby(oof[key]).agg(["sum", "size"])
        ix = rng.integers(0, len(agg), size=(draws, len(agg)))
        gains = agg["sum"].to_numpy()[ix].sum(1) / agg["size"].to_numpy()[ix].sum(1)
        lo, hi = np.quantile(gains, [.025, .975])
        rows.append(dict(cluster=key, n_clusters=len(agg), draws=draws,
                         mae_gain=diff.mean(), p025=lo, p975=hi))
    return pd.DataFrame(rows)


def review_budget(oof, slots=5, increase=.025):
    """Rank forecast risk increases under a fixed illustrative quarterly budget."""
    out = []
    for origin, part in oof.groupby("origin"):
        if not 0 < slots <= len(part):
            raise ValueError("Budget must fit within each quarter")
        events = (part.target - part.current_risk >= increase)
        for model in ["financial", "base", FULL]:
            ranking = part.assign(change=part[model] - part.current_risk).sort_values(
                ["change", "firm"], ascending=[False, True])
            hits = int(events.loc[ranking.head(slots).index].sum())
            out.append(dict(origin=origin, model=model, reviews=slots, hits=hits,
                            events=int(events.sum()), unflagged=int(events.sum()) - hits))
    return pd.DataFrame(out)
