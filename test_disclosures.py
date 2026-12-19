import unittest
import numpy as np
import pandas as pd

from disclosures import factor_profiles, latest_mda


class DocumentTests(unittest.TestCase):
    def test_late_amendment_cannot_replace_a_newer_period(self):
        docs = pd.DataFrame([
            ("A", "Q", 1, 1, False, "a", [1, 0]),
            ("A", "Q", 1, 3, True, "b", [2, 0]),
            ("A", "Q", 2, 2, False, "c", [3, 0]),
            ("A", "Q", 2, 3, True, "d", None),
        ], columns=["firm", "family", "period", "released", "amended", "accession", "vector"])
        self.assertEqual(latest_mda(docs, 1)["A"], [1, 0])
        self.assertEqual(latest_mda(docs, 3)["A"], [3, 0])

    def test_unknown_terms_and_future_documents(self):
        docs = pd.DataFrame([
            (0, "A", 1, "oil prices"), (0, "B", 2, "cargo delays"),
            (1, "A", 3, "cargo delays"), (1, "A", 4, "oil prices"),
            (2, "B", 5, "unseenword"),
        ], columns=["origin", "firm", "factor_id", "text"])
        profiles, words = factor_profiles(docs, cutoff=1)
        self.assertNotIn("unseenword", words)
        self.assertEqual(len(profiles), 3)
        np.testing.assert_allclose(np.vstack(profiles.risk).sum(axis=1), 1)
        original, _ = factor_profiles(docs.iloc[:2], cutoff=1)
        np.testing.assert_allclose(np.vstack(profiles.risk[:2]), np.vstack(original.risk))
