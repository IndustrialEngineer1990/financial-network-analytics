"""Check channel boundaries using hand-computable pairs."""

import unittest
from math import log

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from exposures import build_banks, candidate_banks, topology_grid


def example():
    return pd.DataFrame({
        "firm": ["A", "B", "C", "D"],
        "origin": [2] * 4,
        "sic": ["1234", "1235", "1267", "1999"],
        "assets": [100, 200, 1_000, None],
        "sales": [0, 750_000, -750_000, None],
        "risk": [[0.8, 0.2], [0.5, 0.5], None, None],
        "mda": [[1, 0], [0.5, np.sqrt(0.75)], [0.1, -1], None],
    })


class TestExposures(unittest.TestCase):
    def test_missing_and_isolated_are_distinct(self):
        banks = build_banks(example())
        ids, assets = banks["asset"]
        self.assertEqual(ids, ["A", "B", "C"])
        self.assertEqual(assets[2].nnz, 0)
        self.assertAlmostEqual(assets[0, 1], 0.5)
        # asinh(0.75) = log(2). Sales can be zero or negative.
        sales = banks["sales"][1]
        np.testing.assert_allclose(sales.toarray(), [[0, .5, .5], [.5, 0, 0], [.5, 0, 0]])

    def test_semantic_priors_and_sic_hierarchy(self):
        banks = build_banks(example(), k=1, sic_threshold=.35)
        self.assertAlmostEqual(banks["mda"][1][0, 1], 0.50)
        self.assertEqual(banks["mda"][1][2].nnz, 0)
        expected = 1 - jensenshannon([.8, .2], [.5, .5], base=2)**2
        self.assertAlmostEqual(banks["risk"][1][0, 1], expected)
        # SIC uses prefix thresholds even when k is 1 in every other graph.
        np.testing.assert_allclose(banks["sic"][1].toarray()[0], [0, .7, .35, 0])

    def test_reusable_bank_and_tie_breaking(self):
        frame = example().assign(assets=100)
        bank = candidate_banks(frame.sample(frac=1, random_state=7))["asset"]
        self.assertEqual(bank.firms, ("A", "B", "C", "D"))
        one = bank.select(k=1, max_gap=log(2))
        self.assertEqual(one.nnz, 2)
        self.assertEqual(one[0, 1], 1)
        self.assertEqual(bank.select(k=3).nnz, 12)

    def test_empty_channel_and_invalid_inputs(self):
        frame = example().assign(risk=None)
        self.assertEqual(build_banks(frame)["risk"][1].shape, (0, 0))
        with self.assertRaises(ValueError):
            build_banks(frame.assign(origin=[1, 1, 2, 2]))
        with self.assertRaises(ValueError):
            build_banks(frame.assign(risk=[[2, -1]] * 4))

    def test_fixed_recipe_is_recoverable_from_candidate_banks(self):
        frame = example()
        graphs = {(c, name): graph for c, name, graph in topology_grid(candidate_banks(frame))}
        self.assertEqual(len(graphs), 64)
        selected = build_banks(frame)
        for channel, name in [
            ("asset", "k15_gap_log2"), ("sales", "k15_gap_log2"),
            ("risk", "k15"), ("mda", "k15"), ("sic", "floor0.7"),
        ]:
            self.assertEqual((graphs[channel, name] != selected[channel][1]).nnz, 0)


if __name__ == "__main__":
    unittest.main()
