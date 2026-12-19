"""Annual neighborhood change, excluded from the main prediction models."""

from dataclasses import dataclass
import pandas as pd

from neighbor_metrics import firm_features


@dataclass
class Neighborhood:
    nodes: set
    adjacency: dict


def neighbor_sets(firms, graph):
    """Store identities. An active isolate has an empty neighbor set."""
    peers = {firm: {firms[k] for k in graph.indices[graph.indptr[j]:graph.indptr[j+1]]}
             for j, firm in enumerate(firms)}
    return Neighborhood(set(firms), peers)


def annual_change(history, keys):
    """Apply the original identity comparison at an exact four-quarter lag."""
    records = []
    for origin, frame in keys.groupby("origin"):
        for channel, now in history[origin].items():
            old = history.get(origin - 4, {}).get(channel)
            common = old.nodes & now.nodes if old is not None else set()
            for firm in frame.firm:
                stats = firm_features(firm, now, old, missing_bank=old is None,
                                      common_nodes=common)
                records.append(dict(origin=origin, firm=firm, channel=channel, **stats))
    return pd.DataFrame(records)
