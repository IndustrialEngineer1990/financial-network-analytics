"""Component-wise financial snapshots from an already harmonized fact ledger.

Each value is either a balance or a trailing annual flow in the same unit.
Integer time denotes a quarter. Resolve amendments only when public.
"""

import numpy as np
import pandas as pd

FORMULAS = {
    "leverage": ("liabilities", "assets"),
    "profitability": ("net_income", "assets"),
    "liquidity": ("current_assets", "current_liabilities"),
    "asset_turnover": ("sales", "assets"),
    "cash_ratio": ("cash", "current_liabilities"),
}
COMPONENTS = sorted({x for pair in FORMULAS.values() for x in pair})


def as_of(facts, origins):
    """Return value, source quarter and release quarter for each selected fact.

    Newest reported period takes precedence over late revisions of older
    periods. A missing fact is absence from the ledger, not a withdrawal.
    """
    key = ["firm", "component", "period", "released"]
    if facts[key].isna().any().any() or facts.duplicated(key).any():
        raise ValueError("Each version needs an unambiguous fact key")
    if (facts.released < facts.period).any() or not np.isfinite(facts.value).all():
        raise ValueError("Invalid fact value or release date")
    ordered = facts.sort_values(key)
    rows = []
    for origin in sorted(set(origins)):
        visible = ordered.loc[ordered.released <= origin]
        chosen = visible.drop_duplicates(["firm", "component"], keep="last")
        rows.append(chosen.assign(origin=origin))
    return pd.concat(rows, ignore_index=True)


def financial_panel(facts, universe):
    """Keep all requested keys, even if no filing is available."""
    keys = ["origin", "firm"]
    if universe.duplicated(keys).any() or universe[keys].isna().any().any():
        raise ValueError("Expected a unique snapshot universe")
    selected = as_of(facts, universe.origin.unique())
    values = selected.pivot(index=keys, columns="component", values="value")
    panel = universe.merge(values.reindex(columns=COMPONENTS), on=keys,
                           how="left", validate="one_to_one")
    for name, (num, den) in FORMULAS.items():
        panel[name] = panel[num].div(panel[den].where(panel[den] != 0))
    return panel, selected
