"""Reproducible synthetic disclosures. Contains no company records."""

import numpy as np
import pandas as pd
from scipy.special import expit


def example_data(seed=27, firms=40, quarters=20, horizon=2):
    """Create a fact ledger and a point-in-time universe with future labels.

    Firms share latent sector shocks. Graph features are never used to
    generate labels. A target is a later value of the same synthetic risk
    series, not a fitted probability or a conversion of real rating grades.
    """
    rng = np.random.default_rng(seed)
    counts = 5
    group = np.arange(firms) % counts
    template = rng.normal(size=(counts, 50))
    topics = np.ones((counts, 20))
    for g in range(counts):
        topics[g, 4*g:4*g+4] += 5
    scale = rng.normal(19, 1, firms)
    latent = rng.normal(size=firms)
    cycle = np.zeros(counts)
    ledger, rows, risk_series = [], [], {}
    for t in range(-2, quarters + horizon):
        cycle = 0.72 * cycle + rng.normal(0, 0.35, counts)
        latent = 0.68 * latent + 0.4 * cycle[group] + rng.normal(0, 0.50, firms)
        risk_series[t] = expit(-3 + latent + rng.normal(0, 0.2, firms))
        if t >= quarters:
            continue
        for j, g in enumerate(group):
            firm = f"F{j:03d}"
            assets = np.exp(scale[j] + 0.012*t + rng.normal(0, 0.09))
            sales = assets * np.exp(rng.normal(-0.25, 0.35))
            values = {
                "assets": assets,
                "sales": sales,
                "liabilities": assets * expit(latent[j] + rng.normal(0, .3)),
                "current_assets": assets * rng.uniform(.25, .6),
                "current_liabilities": assets * rng.uniform(.08, .4),
                "net_income": assets * (.05 - .06*latent[j] + rng.normal(0, .03)),
                "cash": assets * rng.uniform(.01, .2),
            }
            for name, amount in values.items():
                # Some companies never report a particular component.
                if (name == "cash" and j % 11 == 0 or
                    name == "sales" and j % 19 == 0 or
                    name == "net_income" and j % 17 == 0 or rng.random() < .08):
                    continue
                release = t + int(rng.random() < .22)
                ledger.append((firm, name, t, release, amount))
                if rng.random() < .09:
                    ledger.append((firm, name, t, release+1, amount*1.03))
            if t < 0:
                continue
            # Surrogate document representations, already known at t.
            mda = .8*template[g] + .6*rng.normal(size=50)
            topics_now = rng.dirichlet(topics[g])
            rows.append(dict(
                origin=t, firm=firm, current_risk=risk_series[t][j],
                rating_age=int(rng.integers(1, 500)),
                sic=None if j == 4 else f"{20+g}{j % 3}{j % 4}",
                mda=mda if rng.random() > .10 else None,
                risk=topics_now if rng.random() > .14 else None,
            ))
    for row in rows:
        row["target"] = risk_series[row["origin"] + horizon][int(row["firm"][1:])]
    return (pd.DataFrame(ledger, columns=["firm", "component", "period", "released", "value"]),
            pd.DataFrame(rows))
