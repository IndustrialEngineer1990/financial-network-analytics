"""A small, paired experiment on the predictive value of network position.

Tune one learner on financial data alone (B0). Refit with the same settings
on the same rows, first adding five availability indicators (BA), then all
fifteen graph features (BN). The primary comparison is BN versus BA.

An earlier, asset-anchored design is shown separately as a diagnostic.
It never chooses the final feature set. All gains are descriptive.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from preprocessing import prepare_fold


SIDES = ("sic", "sales", "risk", "mda")
CHANNELS = ("asset", *SIDES)
FULL = "+".join(CHANNELS)
FLAGS = [f"{name}_channel_missing" for name in CHANNELS]
GRID = {"A": (4, 20), "B": (8, 30), "C": (12, 40)}  # leaves, iterations


def _specs():
    """Enumerate the asset anchor with every subset of its four companions."""
    for k in range(len(SIDES) + 1):
        for subset in combinations(SIDES, k):
            yield ("asset", *subset)


def _validate(panel, ratios, channels, horizon):
    if not isinstance(horizon, (int, np.integer)) or horizon <= 0:
        raise ValueError("horizon must be a positive integer number of quarters")
    if set(channels) != set(CHANNELS) or any(len(cols) != 3 for cols in channels.values()):
        raise ValueError("Each of the five channels needs three network measures")
    names = ["log_rating_age", *(f"missing_{r}" for r in ratios)]
    fields = ["firm", "origin", "target", "rating_age", "current_risk", *FLAGS,
              *ratios, *(col for cols in channels.values() for col in cols)]
    if set(names).intersection(fields):
        raise ValueError("A graph feature would be overwritten by a derived feature")
    if len(set(fields)) != len(fields) or not panel.columns.is_unique:
        raise ValueError("Feature names must be distinct from each other and the target")
    if missing := set(fields).difference(panel.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if panel[["firm", "origin"]].isna().any().any() or panel.duplicated(["firm", "origin"]).any():
        raise ValueError("Each firm and origin must identify one row")
    if not pd.api.types.is_integer_dtype(panel.origin):
        raise ValueError("Use integer quarter ordinals")
    if not panel[["target", "current_risk"]].apply(lambda x: x.between(0, 1)).fillna(False).all().all():
        raise ValueError("Risk values must be observed in [0, 1]")
    if not np.isfinite(panel.rating_age).all() or (panel.rating_age < 0).any():
        raise ValueError("Rating age must be finite and nonnegative")
    if not panel[FLAGS].isin([0, 1]).all().all():
        raise ValueError("Channel availability flags must be binary")
    for name, cols in channels.items():
        values = panel[list(cols)].to_numpy(float)
        unavailable = panel[f"{name}_channel_missing"].to_numpy(bool)
        if not np.isfinite(values).all() or np.any(values[unavailable] != 0):
            raise ValueError(f"Expected finite {name} features and zeros for missing channels")


def _split(panel, origins, ratios, horizon):
    # Labels from the cutoff quarter itself are not yet observable.
    train = panel.loc[panel.origin + horizon < origins[0]].copy()
    valid = panel.loc[panel.origin.isin(origins)].copy()
    if train.empty or valid.empty:
        raise ValueError("Insufficient history for this time split")
    return prepare_fold(train, valid, ratios)


def _predict(train, valid, columns, candidate):
    leaves, iterations = GRID[candidate]
    model = HistGradientBoostingRegressor(
        max_leaf_nodes=leaves, max_iter=iterations, min_samples_leaf=10,
        early_stopping=False, random_state=42,
    )
    model.fit(train[columns], train.target)
    return np.clip(model.predict(valid[columns]), 0, 1)


def _tune(panel, ratios, financial, horizon, start, fold):
    # Validation labels also need to have matured by the outer cutoff.
    eligible = panel.loc[panel.origin + horizon < start, "origin"].unique()
    if len(eligible) < 3:
        raise ValueError("Three mature inner origins required")
    inner = eligible[-3:]
    residuals = {key: [] for key in GRID}
    for origin in inner:
        train, valid = _split(panel, [origin], ratios, horizon)
        for key in GRID:
            predictions = _predict(train, valid, financial, key)
            residuals[key].append(predictions - valid.target.to_numpy())

    rows = []
    for candidate, parts in residuals.items():
        error = np.concatenate(parts)
        rows.append(dict(fold=fold, outer_start=start, first_inner=inner[0],
                         last_inner=inner[-1], candidate=candidate, n=len(error),
                         mae=np.abs(error).mean(), rmse=np.sqrt(np.mean(error**2))))
    best = min(rows, key=lambda row: (row["mae"], row["rmse"], row["candidate"]))
    for row in rows:
        row["selected"] = row is best
    return best["candidate"], rows


def _comparisons(historical):
    yield "primary", "base", FULL, "all_centralities"
    yield "availability", "financial", "base", "availability_flags"
    yield "total", "financial", FULL, "flags_and_centralities"
    if not historical:
        return
    for spec in _specs():
        name = "+".join(spec)
        if name != FULL:
            yield "direct", "base", name, name
        for channel in SIDES:
            if channel not in spec:
                extended = "+".join(x for x in CHANNELS if x in spec or x == channel)
                yield "conditional", name, extended, channel


def contrasts(oof, historical=False):
    """Paired reductions in pooled error. A positive value favors destination."""
    if oof.empty or oof.duplicated(["firm", "origin"]).any():
        raise ValueError("Expect one prediction row per firm and origin")
    names = ["financial", "base", FULL]
    if historical:
        names.extend("+".join(s) for s in _specs() if s != CHANNELS)
    errors = oof[names].sub(oof.target, axis=0)
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("No pairwise row dropping allowed")
    mae, rmse = errors.abs().mean(), np.sqrt(errors.pow(2).mean())
    return pd.DataFrame([
        dict(kind=kind, source=src, destination=dst, added=added, n=len(oof),
             mae_gain=mae[src] - mae[dst], rmse_gain=rmse[src] - rmse[dst])
        for kind, src, dst, added in _comparisons(historical)
    ])


def evaluate(panel, ratio_columns, channels, horizon=2, historical=False):
    """Return wide out-of-fold predictions, selection audit and paired gains.

    Inputs must already respect point-in-time availability. Each origin is an
    integer quarter and its label becomes observable after 'horizon' quarters.
    Synthetic two-quarter timing is an approximation to a calendar-day target.
    There are four minimum training dates, three inner dates and two purges.
    Use historical=True to add the earlier asset-anchored diagnostics.
    """
    ratios = list(ratio_columns)
    _validate(panel, ratios, channels, horizon)
    panel = panel.sort_values(["origin", "firm"]).reset_index(drop=True)
    panel["log_rating_age"] = np.log1p(panel.rating_age)
    financial = ["current_risk", "log_rating_age", *ratios, *[f"missing_{r}" for r in ratios]]
    base = financial + FLAGS
    views = {"financial": financial, "base": base}
    for spec in (_specs() if historical else [CHANNELS]):
        views["+".join(spec)] = base + [col for key in spec for col in channels[key]]

    origins = panel.origin.unique()
    first = 4 + 3 + 2 * horizon
    if len(origins) <= first:
        raise ValueError(f"At least {first + 1} distinct quarters required")
    forecast_blocks, audit = [], []
    # Avoid parallel scheduling overhead on these deliberately small panels.
    with threadpool_limits(limits=1):
        for fold, i in enumerate(range(first, len(origins), 3), start=1):
            dates = origins[i:i + 3]
            chosen, scores = _tune(panel, ratios, financial, horizon, dates[0], fold)
            audit.extend(scores)
            train, valid = _split(panel, dates, ratios, horizon)
            block = valid[["origin", "firm", "target", "current_risk"]].copy()
            block["fold"] = fold
            for name, columns in views.items():
                block[name] = _predict(train, valid, columns, chosen)
            forecast_blocks.append(block)
    oof = pd.concat(forecast_blocks, ignore_index=True)
    return oof, pd.DataFrame(audit), contrasts(oof, historical)
