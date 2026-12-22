# Telematics risk model

Pricing a usage-based insurance (UBI) program: who is likely to claim, and how far their driving data should move their price beyond the traditional rating plan.

[![CircleCI](https://circleci.com/gh/Exios66/telematics-risk.svg?style=shield)](https://circleci.com/gh/Exios66/telematics-risk)
![Python ≥3.10](https://img.shields.io/badge/python-%E2%89%A53.10-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Live case study](https://img.shields.io/badge/case_study-live-orange)](https://exios66.github.io/telematics-risk/)

[![The case-study page](reports/figures/hero.png)](https://exios66.github.io/telematics-risk/)

**[Case study](https://exios66.github.io/telematics-risk/)** (or open `docs/index.html` locally) · **[One-page memo](reports/memo.md)** · **[Model card](reports/model_card.md)** · **[Data card](data/README.md)** · **[Portfolio page](https://exios66.github.io/resume/projects/telematics-risk.html)**

### In 30 seconds

* **Driving data more than doubles risk segmentation.** On 15,000 held-out drivers, Gini rises from 0.28 on the traditional factors to 0.74 with driving data. An explainable GLM, the model an insurer would file, gets 60% of that lift.
* **A rating plan, not just a model.** Five UBI tiers with credibility-weighted factors, capped at 0.70 to 1.25 and kept revenue-neutral by a base-rate off-balance, plus a panel on the case-study page that rates a driver with the filed model live.
* **Fairness and honesty checks.** Every model is refit without sex and credit score, proxies are measured, and a check on real fleet data shows where the synthetic effects don't hold up.

**Skills shown:** Poisson and Gamma GLMs (splines, exposure offsets) · LightGBM with monotone constraints and recalibration · SHAP · bootstrap inference · Bühlmann-Straub credibility · ratemaking (tiers, caps, off-balance) · fairness testing · a reproducible, tested pipeline that generates the page, memo and model card.

| | |
|---|---|
| **+0.46 Gini** | Lift from telematics on held-out drivers: 0.28 (traditional GLM) to 0.74 (LightGBM), paired-bootstrap 95% interval +0.42 to +0.50 |
| **0.99 A/E** | Actual-to-expected claims on the test set after recalibration; the two riskiest deciles, which hold 79% of claims, sit at 1.03 to 1.06, and the other eight are too thin to price one by one |
| **81% discounted** | Share of drivers who earn a UBI discount under a 0.70 to 1.25 capped plan, which needs a ×1.21 base-rate off-balance to stay revenue-neutral |

> **Synthetic data.** The main dataset was generated to emulate a real Canadian UBI program. It is more predictable than real claims, so the absolute Gini values are optimistic. A check on real fleet data (below) does not reproduce the synthetic mileage and harsh-event effects. Read the magnitudes as illustrative; the method and pricing logic are what carry over.

![Lorenz curves](reports/figures/chart2_lorenz.png)

The case study's [rate-a-driver panel](https://exios66.github.io/telematics-risk/) moves a driver's mileage, timing and harsh-event inputs through the filed GLM and shows the tier and premium they land in:

![Rate a driver](reports/figures/rate_a_driver.png)

## Where to start

| Time | Read | For |
|---|---|---|
| 2 minutes | [The memo](reports/memo.md) | The bottom line: what the score is worth, the filed factors and the off-balance |
| 10 minutes | [The case study](https://exios66.github.io/telematics-risk/) | Lift, the rating exhibit, the rate-a-driver panel and the fairness refits, with a glossary |
| Governance | [The model card](reports/model_card.md) | Intended use, limits, the proposed monitoring plan and the regulatory questions it answers |
| The method | [`tiers.py`](src/telematics_risk/tiers.py), [`credibility.py`](src/telematics_risk/credibility.py), [`evaluate.py`](src/telematics_risk/evaluate.py) | Tier cuts, caps and off-balance; Bühlmann-Straub weights; Gini with bootstrap intervals |

## The question

An insurer running a UBI program needs to know two things about each enrolled driver. How likely are they to file a claim next year? And how far should their telematics data move their price, relative to the traditional factors (age, territory, credit, claims history) that already set it? The first is a modelling question. The second is a pricing and product question.

## What's here

| Step | What it does | Code |
|---|---|---|
| Data | Downloads the CSV with a checksum check, validates the schema, and makes a 70/15/15 split stratified on having a claim | `data.py` |
| Features | Annualized mileage, days driven as a share of days insured, harsh-event rates, rush-hour and long-trip shares, policy term, mileage bands. Sparse territories are folded into the base territory; heavy tails are capped at the training 99th percentile | `features.py` |
| Frequency GLMs | Poisson with a log-exposure offset, on traditional factors only and with an 11-term telematics block (splines). A third GLM adds the GBM's top interactions | `models/glm.py` |
| Frequency GBM | LightGBM Poisson with the exposure offset, monotone constraints, 5-fold CV tuning and early stopping, then a two-parameter recalibration on validation | `models/gbm.py` |
| Severity | Gamma GLM and Gamma GBM on claimants, combined into pure premium | `models/` |
| Evaluation | Poisson deviance, exposure-weighted ordered Lorenz and Gini with bootstrap CIs, paired-bootstrap Gini lift, decile lift, double lift, A/E, AUC | `evaluate.py` |
| Explainability | TreeSHAP (global and per driver), SHAP interaction values, PDP/ICE, GLM relativities vs. GBM partial dependence | `explain.py` |
| Pricing | Tiers on the telematics relativity (GBM ÷ traditional GLM) and on the filed GLM's telematics score, credibility-weighted indicated factors, a capped filed plan, off-balance, loss ratio by tier | `tiers.py`, `credibility.py`, `glm_score.py` |
| Fairness | Refits with and without sex and credit score; tier mix and A/E by sex; tier migration; how well telematics reconstructs sex or credit | `fairness.py` |
| Real-data check | One-feature rate ratios on the Irish fleet set, compared with the same behaviours in the synthetic set | `realdata.py` |
| Outputs | Static charts (light and dark), the standalone case-study page with its rate-a-driver panel, the memo and the model card, all generated from the run's results | `plots.py`, `site.py` |

All code is in `src/telematics_risk/`. The memo, model card and case study are generated from the run's outputs (`reports/results.json`, `reports/data_facts.json` and the chart and real-data files in `reports/figures/data/`). The README's numbers are copied by hand from the same run; `tests/test_readme_numbers.py` fails when a rerun moves the headline figures.

## Results (test set, 15,000 drivers)

| Model | Poisson deviance | Gini [95% CI] | A/E | AUC, any claim |
|---|---|---|---|---|
| GLM, traditional factors | 0.268 | 0.284 [0.24, 0.32] | 1.02 | 0.676 |
| GLM, traditional + telematics | 0.227 | 0.560 [0.53, 0.59] | 1.01 | 0.801 |
| GLM + top 3 GBM interactions | 0.226 | 0.567 [0.53, 0.60] | 1.01 | 0.805 |
| LightGBM, GLM's 11 telematics features | 0.191 | 0.695 [0.67, 0.72] | 0.97 | 0.867 |
| LightGBM, all telematics fields | **0.173** | **0.742 [0.72, 0.77]** | 0.99 | **0.892** |

**Findings**

* **Telematics roughly doubles risk segmentation.** The filable GLM captures 60% of the total lift (+0.28 of +0.46). Of the GBM's further +0.18, +0.13 is model flexibility on the GLM's own features and +0.05 comes from the raw device fields the GLM leaves out. The top three GBM interactions add only +0.007 to the GLM.
* **Mileage dominates**, followed by share of days driven and credit score. Share of driving on Thursday ranks fifth. There is no behavioural reason for that, and it is the kind of feature to keep out of a filed plan.
* **Boosting breaks the balance property out of sample.** The GBM matches the training claim total but under-predicts validation claims by ×1.46, because it fits claim-free training drivers closely. A two-parameter Poisson recalibration on validation (intercept ×1.51, slope 1.01) fixes the level without changing the ranking.
* **Pure premium.** The Gini on claim dollars rises from 0.46 (traditional frequency and severity GLMs) to 0.78 (telematics GBMs for both frequency and severity, so the gain mixes the two). Severity is the harder half: Gamma deviance is 1.35 for a flat mean, 1.23 for a GLM and 1.03 for a GBM.
* **Pricing.** Indicated tier factors run from ×0.05 to ×3.71. Capped at 0.70 to 1.25, the plan discounts 81% of drivers and loses 18% of premium before an off-balance of ×1.21. A discount-only launch needs ×1.30.
* **Credibility.** Each tier's indicated factor is credibility-weighted (Bühlmann-Straub, k = 44) toward the model's predicted factor before rounding and capping. The weights run from 0.12 for the tier with the fewest expected claims to 0.92 for the one with the most, and after the caps they change one filed factor: Tier 4 moves from ×0.70 to ×0.75.
* **The filed GLM's own plan.** Tiered on the GLM's telematics score instead of the GBM's, the plan files ×0.70, ×0.70, ×0.70, ×1.15, ×1.25, discounts 60% of drivers and needs a ×1.09 off-balance. The two tierings agree for 49% of drivers and 90% are within one tier. Applied to the traditional frequency at their credibility-weighted factors, the GBM's tiers reach a claim-frequency Gini of 0.70 and the GLM's 0.54; at the capped filed factors, 0.52 and 0.43. The [rate-a-driver panel](https://exios66.github.io/telematics-risk/) runs this GLM in the browser.
* **Fairness.** Dropping sex and credit costs the traditional GLM 0.049 Gini (17% of its segmentation) but the telematics GBM only 0.010 (1.4%) and the filed GLM 0.018 (3.3%). A/E by sex stays near 1 without either factor (0.98 for women and 1.05 for men under the GLM). But 23% of drivers change GBM tier, and telematics predicts sex with an AUC of 0.67. Only 5% change GLM tier, but that is structural, not a sign of a fairer model: the GLM tier depends only on its telematics terms, while the GBM tier is a ratio to a traditional plan that itself changes when the factors are removed.
* **Real data.** On 354 Irish fleet drivers with 62 claims, compared on one scale (rate ratio per doubling, fleet units converted to the synthetic set's), mileage (1.21, CI 0.91 to 1.74) and harsh braking (0.98, CI 0.87 to 1.08) sit below the synthetic effects (1.88 and 1.27). Effects of about 1.43 per SD or more are detectable with this sample. See the [data card](data/README.md#secondary-dataset-real-data-check-irish-fleet-telematics) for the caveats.

## Key decisions

| Choice | Decision and why |
|---|---|
| Model to file | The telematics GLM. Its relativities can be explained factor by factor. The GBM is the benchmark and the source of feature ideas, and it measures what the GLM leaves on the table. |
| What tiers are cut on | The telematics *relativity* (GBM ÷ traditional GLM), not total risk, so a driver isn't surcharged twice for something the base rate already prices. Cuts are validation quintiles. |
| Credibility | Bühlmann-Straub on each tier's claims relative to the model's expectation, with the model's predicted tier factor as the complement: a new program has a model before it has experience. A limited-fluctuation view (1,082-claim standard, complement 1.0) is reported as a sensitivity. |
| Caps | 0.70 to 1.25 in 0.05 steps, with the off-balance reported, plus a discount-only alternative. |
| Exposure | Kept as the Poisson offset. Policy term was added as a rating factor after finding claims scale with exposure^1.87. The data has no contract-term field, so the term is read from days on risk; a filed plan would use the contracted term. |
| Contested factors | Every model is reported with and without sex and credit score. |

## How to run

Python 3.10 or later (CI tests 3.10, 3.11 and 3.13). `make help` lists every target.

```bash
make install
```

```bash
make all
```

`make all` downloads both datasets (checksum verified), writes the data facts, runs the full pipeline (CV tuning and 1,000 bootstraps; about 20 minutes on 4 cores), runs the real-data check, then renders the charts and the case-study page. For a three-minute run with fixed GBM settings and 100 bootstraps:

```bash
make report-fast
```

Tests run on a generated fixture with the dataset's schema, so they don't need the CSV:

```bash
make test
```

`make check` runs the linter and then the tests, as CI does.

The committed reports come from the versions in `requirements-run.txt` on Python 3.13. `make install-run` installs exactly those, so a rerun gives the same numbers.

Outputs: `reports/results.json`, `reports/tables/*.csv`, `reports/figures/*.png` (light and `-dark` versions) with their chart data in `reports/figures/data/`, `reports/memo.md`, `reports/model_card.md` and `docs/index.html` (self-contained; open it directly). GitHub Pages serves `docs/` from `main` as-is, so merging a rebuilt page publishes it to [GitHub Pages](https://exios66.github.io/telematics-risk/) with no GitHub Actions workflow.

The README images come from the built page. Install Playwright (`make install-browser`) to regenerate them; the same install turns on the browser tests in `tests/browser/`, which otherwise skip:

```bash
make screenshots
```

## Repository layout

```
src/telematics_risk/
  pipeline.py            end-to-end run; writes reports/results.json and the chart data
  data.py, features.py   download and checksum, split, feature engineering
  models/glm.py, gbm.py  Poisson/Gamma GLMs and LightGBM (monotone, recalibrated)
  evaluate.py            Gini, Lorenz, lift, A/E, bootstrap and paired-bootstrap intervals
  explain.py             SHAP, interactions, partial dependence, GLM relativities
  tiers.py, credibility.py, glm_score.py   tiers, Bühlmann-Straub, capped filed plan
  fairness.py            contested-factor refits, A/E and tier mix by group, proxies
  realdata.py            the real fleet-data check
  plots.py, site.py      static charts; the page, memo and model card from templates
  site_assets/           page template, CSS, vanilla-JS charts, memo and model-card templates
tests/                   unit tests and a whole-pipeline run on a generated fixture; tests/browser/ drives the page
reports/                 results.json, tables, figures, memo.md, model_card.md (generated)
docs/index.html          the case-study page GitHub Pages serves (generated)
scripts/screenshots.py   README and social-preview images from the built page
requirements-run.txt     the exact library versions behind the committed reports
CHANGELOG.md             what changed in each release
CITATION.cff             how to cite this project and its data sources
```

## Limits

* The data is synthetic, and the real-data check fails to reproduce its main effects.
* There is no night-driving, phone-use or speed-versus-limit field, though real programs lean on all three.
* Claims and telematics come from the same period, so the score is concurrent, not a leading indicator.
* There is no retention model. Price changes alter who stays, and this project doesn't model that.

## Data and licenses

* So, Boucher and Valdez, "Synthetic Dataset Generation of Driver Telematics," *Risks* 9(4), 58 (2021). Paper CC BY 3.0. The data is downloaded from the authors' page and not re-hosted.
* Murphy et al., Irish fleet telematics with claims, Mendeley Data (2024), CC BY 4.0. Downloaded, not re-hosted.

Code: MIT.

## Author

Jack J. Burleson · [portfolio](https://exios66.github.io/resume/) · [this project on the portfolio](https://exios66.github.io/resume/projects/telematics-risk.html)
