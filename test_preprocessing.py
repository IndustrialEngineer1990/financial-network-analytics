"""Behavioral checks for the fold-local financial transform."""

import unittest

import numpy as np
import pandas as pd

from preprocessing import _training_predictors, prepare_fold


class FinancialFoldTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        rows = pd.DataFrame({
            "firm": np.tile(np.arange(40), 4),
            "origin": np.repeat(np.arange(4), 40),
            "profitability": rng.normal(0, 0.1, size=160),
            "leverage": rng.uniform(0, 1, size=160),
            "rating": rng.integers(1, 10, size=160),
            "centrality": rng.random(160),
        })
        rows.loc[::3, "leverage"] = np.nan
        rows.loc[::4, "profitability"] = np.nan
        self.train, self.valid = rows.iloc[:120].copy(), rows.iloc[120:].copy()
        self.cols = ["profitability", "leverage"]

    def test_held_out_peers_do_not_change_a_prediction(self):
        fit, scored = prepare_fold(self.train, self.valid, self.cols)
        # Row 120 needs both financial ratios. Entire other validation rows
        # can disappear without affecting either its values or training data.
        solo_fit, solo = prepare_fold(self.train, self.valid.iloc[:1], self.cols)
        pd.testing.assert_frame_equal(fit, solo_fit)
        pd.testing.assert_frame_equal(scored.iloc[:1], solo)
        self.assertTrue(np.isfinite(solo[self.cols].to_numpy()).all())
        self.assertEqual(solo.at[120, "missing_leverage"], 1)
        self.assertTrue(pd.isna(self.valid.at[120, "leverage"]))

    def test_predictor_medians_respect_origin_availability(self):
        quarter = pd.Series([0, 1, 1, 2, 3])
        frame = pd.DataFrame({"x": [np.nan, 1, np.nan, np.nan, 8]})
        result = _training_predictors(frame, quarter)
        np.testing.assert_array_equal(result.x, [0, 1, 1, 1, 8])

    def test_original_missingness_and_unrelated_columns(self):
        fit, _ = prepare_fold(self.train, self.valid, self.cols)
        alternate, _ = prepare_fold(
            self.train.assign(centrality=1000, rating=0), self.valid, self.cols[::-1]
        )
        pd.testing.assert_frame_equal(fit[self.cols], alternate[self.cols])
        for col in self.cols:
            np.testing.assert_array_equal(fit[f"missing_{col}"], self.train[col].isna())
        pd.testing.assert_series_equal(fit["rating"], self.train["rating"])

    def test_clipping_uses_train_quantiles_and_economic_bounds(self):
        train = self.train.assign(leverage=np.linspace(-1, 2, len(self.train)))
        valid = self.valid.assign(leverage=8)
        fit, scored = prepare_fold(train, valid, ["leverage"])
        self.assertEqual(fit.leverage.min(), 0)
        np.testing.assert_allclose(scored.leverage, 1.97)
        self.assertEqual(scored.missing_leverage.sum(), 0)

    def test_invalid_partitions_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "strictly precede"):
            prepare_fold(self.train, self.valid.assign(origin=2), self.cols)
        with self.assertRaisesRegex(ValueError, "No observed training"):
            prepare_fold(self.train.assign(leverage=np.nan), self.valid, self.cols)
        with self.assertRaisesRegex(ValueError, "registry"):
            prepare_fold(self.train, self.valid, ["rating"])


if __name__ == "__main__":
    unittest.main()
