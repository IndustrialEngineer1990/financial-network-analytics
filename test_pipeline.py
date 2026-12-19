"""Behavioral checks for the boundaries between financial and network stages."""

import unittest
import numpy as np
import pandas as pd

from evaluation import FULL
from exposures import build_banks, SIC_LEVELS
from graph_panel import graph_panel, FEATURES, MEASURES
from network_centrality import network_features
from paired_diagnostics import paired_resampling, review_budget
from sic_blocks import sic_centrality_from_nodes
from snapshots import as_of, financial_panel
from synthetic import example_data
from turnover import Neighborhood, annual_change


class PipelineTests(unittest.TestCase):
    def test_temporal_precedence(self):
        facts = pd.DataFrame([
            ("A", "assets", 1, 1, 90), ("A", "assets", 1, 2, 93),
            ("A", "assets", 2, 3, 100), ("A", "assets", 1, 4, 900),
            ("A", "liabilities", 1, 1, 50), ("A", "current_liabilities", 1, 1, 0),
        ], columns=["firm", "component", "period", "released", "value"])
        keys = pd.DataFrame({"origin": [1, 2, 3, 4], "firm": "A"})
        frame, _ = financial_panel(facts, keys)
        self.assertEqual(frame.assets.tolist(), [90, 93, 100, 100])
        self.assertEqual(frame.leverage.iloc[-1], .5)
        self.assertTrue(frame.liquidity.isna().all())
        with self.assertRaises(ValueError):
            as_of(pd.concat([facts, facts]), [1])

    def test_sic_block_matches_explicit_graph_at_each_threshold(self):
        codes = ["1234", "1234", "1235", "1244", "1301", "2000"]
        ids = list("ABCDEF")
        nodes = pd.DataFrame(dict(cik=ids, sic4=codes))
        snap = pd.DataFrame(dict(firm=ids, sic=codes, sales=None,
                                 assets=None, mda=None, risk=None))
        for t in SIC_LEVELS:
            _, graph = build_banks(snap, sic_threshold=t)["sic"]
            direct = network_features(graph, ids)
            shortcut, _ = sic_centrality_from_nodes(nodes, t, 1.)
            cols = ["degree_centrality", "weighted_clustering_coefficient",
                    "componentwise_weighted_eigenvector_centrality"]
            np.testing.assert_allclose(direct[MEASURES], shortcut[cols], atol=1e-8)

    def test_original_triangle_and_isolate(self):
        graph = [[0, 1, .125, 0], [1, 0, 1, 0], [.125, 1, 0, 0], [0, 0, 0, 0]]
        scores = network_features(graph, list("ABCD"))
        np.testing.assert_allclose(scores.weighted_clustering, [.5, .5, .5, 0])
        self.assertEqual(scores.iloc[0].degree_centrality, 2/3)
        self.assertAlmostEqual(np.linalg.norm(scores.component_eigenvector), 1.)

    def test_graph_is_independent_of_labels_and_input_order(self):
        facts, universe = example_data(quarters=2)
        panel, _ = financial_panel(facts, universe)
        left, _, _ = graph_panel(panel)
        right, _, _ = graph_panel(panel.iloc[::-1].assign(target=.99))
        cols = [c for cs in FEATURES.values() for c in cs]
        index = ["firm", "origin"]
        pd.testing.assert_frame_equal(left.set_index(index)[cols].sort_index(),
                                      right.set_index(index)[cols].sort_index())

    def test_turnover_separates_churn_isolates_and_unavailability(self):
        old = Neighborhood(set("ABCD"), {"A": set("BD"), "B": {"A"}, "C": set(), "D": {"A"}})
        new = Neighborhood(set("ABCE"), {"A": set("BE"), "B": {"A"}, "C": set(), "E": {"A"}})
        history = {0: {"risk": old}, 3: {"risk": new}, 4: {"risk": new}}
        keys = pd.DataFrame({"origin": [3, 4, 4, 4], "firm": list("AACE")})
        rows = annual_change(history, keys)
        self.assertEqual(rows.loc[0, "availability_state"], "PRIOR_BANK_MISSING")
        self.assertAlmostEqual(rows.loc[1, "all_turnover"], 2/3)
        self.assertEqual(rows.loc[1, "common_turnover"], 0)
        self.assertTrue(pd.isna(rows.loc[2, "all_turnover"]))
        self.assertEqual(rows.loc[2, "all_both_empty"], 1)
        self.assertEqual(rows.loc[3, "pair_observed"], 0)

    def test_paired_gains_and_budget(self):
        frame = pd.DataFrame(dict(origin=[0, 0, 1, 1], firm=list("ABAB"),
                                  target=[.5, 0, .5, 0], current_risk=.1,
                                  base=.25, financial=.25))
        frame[FULL] = frame.target
        checks = paired_resampling(frame, draws=50)
        np.testing.assert_allclose(checks[["p025", "p975"]], .25)
        budget = review_budget(frame, slots=1)
        self.assertTrue((budget.reviews == 1).all())
        self.assertEqual(budget.loc[budget.model == FULL, "hits"].sum(), 2)
