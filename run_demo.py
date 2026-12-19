"""Run the synthetic credit-forecast experiment from a clean Python environment."""

import argparse
from pathlib import Path
import pandas as pd

from synthetic import example_data
from snapshots import FORMULAS, financial_panel
from graph_panel import FEATURES, graph_panel
from evaluation import evaluate
from paired_diagnostics import paired_resampling, review_budget


def run(output, historical=False):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    ledger, universe = example_data()
    panel, selected = financial_panel(ledger, universe)
    enriched, graph_stats, changes = graph_panel(panel)
    oof, tuning, gains = evaluate(enriched, list(FORMULAS), FEATURES,
                                  horizon=2, historical=historical)
    tables = {
        "selected_facts": selected,
        "graph_audit": graph_stats,
        "network_positions": enriched[["origin", "firm"] + [
            c for key, cols in FEATURES.items() for c in [f"{key}_channel_missing", *cols]]],
        "annual_change": changes,
        "selection": tuning,
        "predictions": oof,
        "paired_gains": gains,
        "resampling": paired_resampling(oof),
        "review_budget": review_budget(oof),
    }
    for name, df in tables.items():
        df.to_csv(output / f"{name}.csv", index=False, float_format="%.10g")
    print("Synthetic illustration only. Positive gain means lower forecast error.")
    print(gains.head(3).to_string(index=False))
    print(f"Wrote {len(tables)} tables to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", action="store_true",
                        help="Include the earlier asset-anchored subset comparisons")
    parser.add_argument("--output", default="outputs", help="Directory for synthetic CSVs")
    args = parser.parse_args()
    run(args.output, args.historical)
