# Financial network analytics

**Does a firm's position among its peers improve credit risk forecasts once we already know which disclosures are available?**

Two firms can both have zero neighbors. One disclosed its risk factors but had no close peers. The other filed no usable risk text. A forecasting model could learn from the missing disclosure alone. This experiment measures how much the **network position itself** adds after accounting for coverage.

Selected methods from the doctoral research of **Yiğit Yılmayan** in Industrial Engineering at Istanbul Technical University. The public example runs locally on synthetic data.

## Run the example

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python run_demo.py
```

Open `outputs/paired_gains.csv` first. The example generates 40 synthetic firms over 20 quarterly forecast dates, builds 100 graphs and evaluates 360 matched forecasts across three expanding-window splits. No downloads or credentials are needed after installation.

## Read the comparison

Each row in `outputs/predictions.csv` contains the same firm, date and future outcome for all three forecasts. The target is a continuous synthetic risk score two quarters ahead.

| Model | Inputs | Count |
| --- | --- | ---: |
| B0 · Financial | Current risk, log rating age, five financial ratios and five missing-value flags | 12 |
| BA · Coverage | B0 plus a missing-channel indicator for each of the five networks | 17 |
| BN · Network | BA plus three position measures per network | 32 |

The primary statistic is **MAE(BA) − MAE(BN)**. A positive value means that adding network position lowered mean absolute error. The other two rows measure coverage alone and the combined contribution. These are paired predictive comparisons. They do not estimate causal effects.

With the included seed and tested dependencies, the primary gain is approximately **−0.000643**. The network model has slightly higher error on this draw. Graph scores are never used to construct the synthetic outcome. The result illustrates how to read the comparison and says nothing about the empirical study.

## Follow one observation

1. [Resolve financial facts](snapshots.py). Pick the newest reported period available at the forecast date, then its latest visible revision. Each component has its own reporting history. Calculate five ratios and retain the source periods in `selected_facts.csv`.
2. [Build five peer networks](exposures.py). Use the observed exposures before financial imputation. A firm can be active in one network and absent from another. Inspect coverage, edge counts and isolates in `graph_audit.csv`.
3. [Measure network position](network_centrality.py). Compute normalized degree, weighted triangle clustering and a weighted eigenvector score within each connected component. [Join by firm and quarter](graph_panel.py) to get 15 features in `network_positions.csv`. Eigenvector magnitudes have a separate normalization in each component.
4. [Prepare each training split](preprocessing.py). Preserve missingness, apply training-only 1st and 99th percentiles with fixed bounds, then fit separate random forests for incomplete ratios. Each forest reads the same incomplete inputs. A completed ratio never feeds another imputer.
5. [Select and compare forecasts](evaluation.py). Use only labels that have matured strictly before the split. Refit preprocessing for each inner and outer split. Pool three inner dates to select a histogram gradient boosting configuration on B0 by MAE, then RMSE, then candidate ID. Refit all three models on identical rows with that configuration. See `selection.csv`.
6. [Inspect paired errors](paired_diagnostics.py). Resample fixed predictions separately by firm and by date. Compare the five largest predicted risk increases each quarter against an illustrative increase threshold of 0.025. See `resampling.csv` and `review_budget.csv`. The intervals omit refitting uncertainty and the example has only nine test dates.

## What defines a peer?

The graphs are undirected similarity networks. A link represents a proxy for shared exposure. It does not imply a transaction or a contractual relationship.

| Channel | Similarity | Admission rule |
| --- | --- | --- |
| Asset size | Exponential decay in absolute log asset distance | Mutual 15 nearest neighbors, asset ratio at most 2 |
| Sales size | Exponential decay in the gap between inverse hyperbolic sine transforms of trailing sales in USD millions | Mutual 15 nearest neighbors, transformed gap at most ln(2) |
| SIC industry | Weights of 0.15, 0.35, 0.70 and 1.00 for one to four matching leading digits | At least three matching digits, no neighbor cap |
| MD&A | Cosine similarity of document vectors | Mutual 15 nearest neighbors, similarity at least 0.50 |
| Risk Factors | One minus Jensen–Shannon divergence in bits between topic profiles | Mutual 15 nearest neighbors with positive similarity |

For the four non-SIC channels, the largest selected edge weight per snapshot sets the scale for weighted clustering. SIC retains its fixed hierarchy weights. Degree uses the number of active firms in that channel minus one as its denominator.

## Additional analyses

- **Changing peers.** [Annual change](turnover.py) compares neighbor identities four quarters apart. [The underlying functions](neighbor_metrics.py) calculate retention and one minus Jaccard similarity on both the full and common firm universes. Two empty sets leave turnover undefined. These diagnostics appear in `annual_change.csv` and stay outside the forecasting models.
- **Marginal contribution of each channel.** Run `python run_demo.py --historical --output expanded`. This reproduces the structure of an earlier comparison with asset size always present and every subset of the four remaining channels. The 50 rows include 16 direct comparisons against BA, 32 single-channel additions and the two B0 comparisons. These diagnostics never select the main model.
- **Independent checks.** [The SIC block method](sic_blocks.py) computes the same statistics using counts of identical industry codes. [Tests](test_pipeline.py) compare it with explicit graphs at all four thresholds. [Disclosure examples](disclosures.py) separately demonstrate time-aware MD&A selection and training-only topic estimation with passage weights proportional to the square root of character count. The default run uses generated vectors.
- **Topology options.** `topology_grid` in [exposures.py](exposures.py) enumerates 64 single-channel candidates. The example fixes its network rules in advance and performs no empirical topology search.

## Scope and provenance

The SIC block and neighborhood comparison functions were extracted from the research code. The other modules are compact adaptations or new examples prepared with AI assistance for this public repository. The [synthetic generator](synthetic.py) starts with harmonized financial facts and simulated text representations. It does not process raw filings or train a document embedding model.

This is a methods sample. It reduces the financial panel from 25 ratios to five, uses a small learner grid and constructs pairwise distances in memory. It excludes issuer records, proprietary ratings, trained models, production infrastructure and unpublished estimates. Reproducing the full research study requires separate inputs and protocols.
