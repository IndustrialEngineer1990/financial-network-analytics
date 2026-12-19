"""Join a quarter's five active graphs to the forecast universe by ID."""

from math import log
import pandas as pd

from exposures import build_banks, CHANNELS
from network_centrality import network_features
from turnover import annual_change, neighbor_sets

MEASURES = ["degree_centrality", "weighted_clustering", "component_eigenvector"]
FEATURES = {key: [f"{key}_{m}" for m in MEASURES] for key in CHANNELS}


def graph_panel(panel):
    """Build graph inputs independently of response labels and completed ratios."""
    records, diagnostics, history = [], [], {}
    for origin, snap in panel.groupby("origin", sort=True):
        inputs = snap[["firm", "assets", "sales", "sic", "mda", "risk"]]
        banks = build_banks(inputs, k=15, sic_threshold=.70,
                            asset_ratio_cap=2., sales_gap_cap=log(2))
        history[origin] = {}
        joined = snap[["origin", "firm"]].copy().set_index("firm")
        for name, (firms, graph) in banks.items():
            history[origin][name] = neighbor_sets(firms, graph)
            if graph.nnz and name != "sic":
                graph = graph / graph.data.max()
            scores = network_features(graph, firms).set_index("firm")
            active = joined.index.isin(scores.index)
            joined[f"{name}_channel_missing"] = (~active).astype("int8")
            vals = scores[MEASURES].reindex(joined.index, fill_value=0.)
            joined[FEATURES[name]] = vals.to_numpy()
            diagnostics.append(dict(
                origin=origin, channel=name, active=len(firms),
                unavailable=len(joined)-len(firms), isolates=int(scores.isolate.sum()),
                edges=graph.nnz // 2,
            ))
        records.append(joined.reset_index())
    features = pd.concat(records, ignore_index=True)
    merged = panel.merge(features, on=["origin", "firm"], validate="one_to_one", how="left")
    return merged, pd.DataFrame(diagnostics), annual_change(history, panel[["origin", "firm"]])
