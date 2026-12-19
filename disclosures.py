"""Small, independent text-bank example. No downloaded filings or embeddings.

MD&A inputs already have vectors. For Risk Factors, each state contains
only the factors in effect at its snapshot. Train a topic model on unique
training passages, then transform held-out passages with the same vocabulary.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


def latest_mda(filings, cutoff):
    """Resolve usable amendments within reporting period before firm selection."""
    keys = ["firm", "family", "period"]
    order = ["released", "amended", "accession"]
    eligible = filings.loc[(filings.released <= cutoff) & filings.vector.notna()]
    if eligible[keys + order].isna().any().any() or eligible.accession.duplicated().any():
        raise ValueError("Require complete filing keys and unique accessions")
    versions = eligible.sort_values(keys + order).drop_duplicates(keys, keep="last")
    return versions.sort_values(
        ["firm", "period", *order], ascending=[True, False, False, False, True]
    ).drop_duplicates("firm").set_index("firm").vector.rename("mda")


def factor_profiles(states, cutoff, topics=3):
    """Return per-firm topic profiles and fitted vocabulary for inspection.

    Each row is a distinct active factor with origin, firm, factor_id, text.
    Cutoff is the first excluded training origin. Inputs must already reflect
    amendments and state carry-forward. Use a new fit for each training split.
    """
    keys = ["origin", "firm", "factor_id"]
    if states[keys].isna().any().any() or states.duplicated(keys).any():
        raise ValueError("Each active factor must appear once per firm and origin")
    if not all(isinstance(t, str) and t.strip() for t in states.text):
        raise ValueError("Expected non-empty factor passages")
    train_text = sorted(set(states.loc[states.origin < cutoff, "text"]))
    if not train_text:
        raise ValueError("No training passages")
    vocab = CountVectorizer(stop_words="english")
    counts = vocab.fit_transform(train_text)
    model = LatentDirichletAllocation(n_components=topics, learning_method="online",
                                      max_iter=8, random_state=17, n_jobs=1)
    model.fit(counts)
    result = []
    for (t, firm), group in states.groupby(["origin", "firm"], sort=True):
        matrix = vocab.transform(group.text)
        # Drop passages entirely outside the training vocabulary.
        keep = matrix.getnnz(axis=1) > 0
        if not keep.any():
            continue
        theta = model.transform(matrix[keep])
        weights = np.sqrt(group.text.str.len().to_numpy()[keep])
        profile = np.average(theta, axis=0, weights=weights)
        result.append((t, firm, profile / profile.sum()))
    return pd.DataFrame(result, columns=["origin", "firm", "risk"]), vocab.get_feature_names_out()
