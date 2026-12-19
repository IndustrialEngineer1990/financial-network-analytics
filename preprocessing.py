"""Fold-local financial preprocessing for the synthetic network experiment.

A five-ratio adaptation of the network study's financial comparator.
Clip observed ratios first, then complete each ratio separately. Each training
partition is processed as one batch. The caller enforces label maturity and
refits on every inner and outer split. Never fit this stage on a pooled panel.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


# Numerical safeguards from the financial ratio registry. Ratios are decimals.
BOUNDS = {
    "leverage": (0, 5),          # liabilities / assets
    "profitability": (-5, 5),    # net income / assets
    "liquidity": (0, 100),       # current assets / current liabilities
    "asset_turnover": (0, 20),   # revenue / assets
    "cash_ratio": (0, 30),       # cash / current liabilities
}

# Intersection of the ordered candidate lists and the five demo inputs.
# No lags, ratings, industry variables, text or graph features enter completion.
PREDICTORS = {
    "liquidity": ("cash_ratio", "leverage", "profitability", "asset_turnover"),
    "cash_ratio": ("liquidity", "leverage", "profitability"),
    "leverage": ("profitability", "liquidity"),
    "profitability": ("asset_turnover", "leverage"),
    "asset_turnover": ("profitability",),
}


def _training_predictors(frame: pd.DataFrame, origins: pd.Series) -> pd.DataFrame:
    """Fill predictor slots with same-origin medians, then prior medians or zero."""
    filled = frame.fillna(frame.groupby(origins).transform("median"))
    # Only all-missing origin/ratio groups require the second pass. The
    # donor pool is always the original clipped frame, never filled values.
    for origin in origins[filled.isna().any(axis=1)].unique():
        rows = origins == origin
        earlier = frame.loc[origins < origin]
        if not earlier.empty:
            filled.loc[rows] = filled.loc[rows].fillna(earlier.median())
    return filled.fillna(0.0)


def _design(raw: pd.DataFrame, filled: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Pair financial predictors with their original missingness indicators."""
    return np.column_stack((filled[columns].to_numpy(), raw[columns].isna().to_numpy()))


def prepare_fold(
    train: pd.DataFrame, valid: pd.DataFrame, columns: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return copies with completed ratios and original missing_<ratio> flags.

    Use linear 1st and 99th percentiles from observed training values. Apply
    the same bounds and models to validation. Every imputer reads the same
    incomplete, clipped matrix. The completed output never feeds another fit.
    A training median handles limited support. A wholly absent training ratio
    raises an error rather than borrowing a statistic from validation.
    """
    cols = list(columns)
    if not cols or len(set(cols)) != len(cols) or not set(cols) <= BOUNDS.keys():
        raise ValueError("Expected distinct names from the financial ratio registry.")
    for frame in (train, valid):
        if frame.empty or not frame.columns.is_unique or frame["origin"].isna().any():
            raise ValueError("Require nonempty folds, unique columns and known origins.")
        if frame.duplicated(["firm", "origin"]).any() or frame["firm"].isna().any():
            raise ValueError("Require one observation per known firm and origin.")
    if train["origin"].max() >= valid["origin"].min():
        raise ValueError("Training origins must strictly precede validation.")

    raw = [
        frame[cols].astype(float).replace([np.inf, -np.inf], np.nan)
        for frame in (train, valid)
    ]
    limits = raw[0].quantile([0.01, 0.99], interpolation="linear")
    for name in cols:
        if limits[name].isna().any():
            raise ValueError(f"No observed training values for {name}.")
        limits[name] = limits[name].clip(*BOUNDS[name])
    clipped = [
        x.clip(lower=limits.loc[0.01], upper=limits.loc[0.99], axis=1) for x in raw
    ]
    observed = clipped[0].notna()
    support = observed.mean()
    medians = clipped[0].median()
    outputs = [train.copy(), valid.copy()]
    inputs = [_training_predictors(clipped[0], train["origin"]), clipped[1].fillna(medians)]
    guardrails = clipped[0].quantile([0.01, 0.99])

    for name in cols:
        predictors = [
            other for other in PREDICTORS[name]
            if other in cols and support[other] >= 0.02
        ]
        fit_rows = observed[name]
        model = None
        # Smaller support and tree budgets keep the synthetic run lightweight.
        if predictors and fit_rows.sum() >= 30:
            model = RandomForestRegressor(
                n_estimators=24, max_depth=14, min_samples_leaf=10,
                max_samples=0.8, max_features=0.7, n_jobs=1, random_state=20310811,
            )
            model.fit(
                _design(clipped[0], inputs[0], predictors)[fit_rows.to_numpy()],
                clipped[0].loc[fit_rows, name],
            )

        for x, filled, out in zip(clipped, inputs, outputs):
            values = x[name].copy()
            missing = values.isna()
            if missing.any():
                if model is None:
                    values.loc[missing] = medians[name]
                else:
                    design = _design(x, filled, predictors)[missing.to_numpy()]
                    values.loc[missing] = np.clip(model.predict(design), *guardrails[name])
            out[name] = values
            out[f"missing_{name}"] = missing.astype("int8")
    return outputs[0], outputs[1]
