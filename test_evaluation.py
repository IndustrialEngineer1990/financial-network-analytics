"""Regression checks on an independently generated miniature panel."""
import unittest

import numpy as np
import pandas as pd

from evaluation import CHANNELS, FULL, contrasts, evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(82)
        size = 12 * 10
        self.panel = pd.DataFrame({
            "origin": np.repeat(np.arange(12), 10),
            "firm": list("ABCDEFGHIJ") * 12,
            "current_risk": rng.random(size),
            "target": rng.random(size),
            "rating_age": rng.integers(1, 700, size),
            "leverage": rng.random(size),
        })
        self.channels = {}
        for key in CHANNELS:
            features = [f"{key}_{metric}" for metric in ("degree", "cluster", "eigen")]
            self.channels[key] = features
            self.panel[features] = rng.random((size, 3))
            self.panel[f"{key}_channel_missing"] = 0

    def test_unmatured_labels_cannot_change_selection_or_predictions(self):
        # Origin 11 is the only outer test. Labels at or after 9 are unknown.
        oof, audit, _ = evaluate(self.panel, ["leverage"], self.channels)
        self.panel.loc[self.panel.origin >= 9, "target"] = 0
        other, scores, _ = evaluate(self.panel, ["leverage"], self.channels)
        self.assertEqual(oof.origin.unique().tolist(), [11])
        pd.testing.assert_frame_equal(oof.drop(columns="target"), other.drop(columns="target"))
        pd.testing.assert_frame_equal(audit, scores)

    def test_extra_views_do_not_change_selection(self):
        _, audit, _ = evaluate(self.panel, ["leverage"], self.channels)
        self.panel[self.channels["risk"]] = 0.0
        self.panel["risk_channel_missing"] = 1
        oof, scores, comparison = evaluate(
            self.panel, ["leverage"], self.channels, historical=True
        )
        pd.testing.assert_frame_equal(audit, scores)
        self.assertEqual((comparison.kind == "conditional").sum(), 32)
        self.assertTrue((comparison.n == len(oof)).all())

    def test_sign_and_missing_pairs(self):
        paired = pd.DataFrame({
            "firm": ["A", "B"], "origin": [1, 1], "target": [0.1, 0.2],
            "financial": [0.2, 0.3], "base": [0.1, 0.5], FULL: [0.1, 0.3],
        })
        gains = contrasts(paired).set_index("kind")
        self.assertAlmostEqual(gains.loc["primary", "mae_gain"], 0.1)
        self.assertAlmostEqual(gains.loc["availability", "mae_gain"], -0.05)
        self.assertAlmostEqual(gains.loc["total", "mae_gain"], 0.05)
        paired.loc[0, FULL] = np.nan
        with self.assertRaises(ValueError):
            contrasts(paired)

    def test_duplicate_key_rejected(self):
        twice = pd.concat([self.panel, self.panel.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            evaluate(twice, ["leverage"], self.channels)


if __name__ == "__main__":
    unittest.main()
