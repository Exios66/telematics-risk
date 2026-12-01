# Telematics risk model

Scoring drivers in a usage-based insurance (UBI) program into risk tiers, and measuring how much their driving data improves on a traditional rating plan.

**[Case study](https://exios66.github.io/telematics-risk/)** (interactive page; [source](site/index.html)) · **[One-page memo](reports/memo.md)** · **[Data card](data/README.md)**

| | |
|---|---|
| **+0.46 Gini** | Lift from telematics on held-out drivers: 0.28 (traditional GLM) to 0.74 (LightGBM), paired-bootstrap 95% interval +0.42 to +0.50 |
| **0.99 A/E** | Actual-to-expected claims on the test set after recalibration; the two riskiest deciles, which hold 79% of claims, sit at 1.03 to 1.06, and the other eight are too thin to price one by one |
| **81% discounted** | Share of drivers who earn a UBI discount under a 0.70 to 1.25 capped plan, which needs a ×1.23 base-rate off-balance to stay revenue-neutral |

> **Synthetic data.** The main dataset was generated to emulate a real Canadian UBI program. It is more predictable than real claims, so the absolute Gini values are optimistic. A check on real fleet data (below) does not reproduce the synthetic mileage and harsh-event effects. Read the magnitudes as illustrative; the method and pricing logic are what carry over.

![Lorenz curves](reports/figures/chart2_lorenz.png)

## The question

An insurer running a UBI program needs to know two things about each enrolled driver. How likely are they to file a claim next year? And how far should their telematics data move their price, relative to the traditional factors (age, territory, credit, claims history) that already set it? The first is a modelling question. The second is a pricing and product question.

## What's here

| Step | What it does | Code |
|---|---|---|
| Data | Downloads the CSV with a checksum check, validates the schema, and makes a 70/15/15 split stratified on having a claim | `data.py` |
| Features | Annualized mileage, harsh-event rates, rush-hour and long-trip shares, policy term, mileage bands. Sparse territories are folded into the base territory; heavy tails are capped at the training 99th percentile | `features.py` |
| Frequency GLMs | Poisson with a log-exposure offset, on traditional factors only and with an 11-term telematics block (splines). A third GLM adds the GBM's top interactions | `models/glm.py` |
| Frequency GBM | LightGBM Poisson with the exposure offset, monotone constraints, 5-fold CV tuning and early stopping, then a two-parameter recalibration on validation | `models/gbm.py` |
| Severity | Gamma GLM and Gamma GBM on claimants, combined into pure premium | `models/` |
| Evaluation | Poisson deviance, exposure-weighted ordered Lorenz and Gini with bootstrap CIs, paired-bootstrap Gini lift, decile lift, double lift, A/E, AUC | `evaluate.py` |
| Explainability | TreeSHAP (global and per driver), SHAP interaction values, PDP/ICE, GLM relativities vs. GBM partial dependence | `explain.py` |
| Pricing | Tiers on the telematics relativity (GBM ÷ traditional GLM), indicated factors, a capped filed plan, off-balance, loss ratio by tier | `tiers.py` |
| Fairness | Refits with and without sex and credit score; tier mix and A/E by sex; tier migration; how well telematics reconstructs sex or credit | `fairness.py` |
| Real-data check | One-feature rate ratios on the Irish fleet set, compared with the same behaviours in the synthetic set | `realdata.py` |
| Outputs | Static charts (light and dark), the standalone case-study page and the memo, all generated from the run's results | `plots.py`, `site.py` |

All code is in `src/telematics_risk/`. The pipeline modules replace the exploratory notebooks in the original plan: the memo and case study are generated from the run's outputs (`reports/results.json`, `reports/data_facts.json` and the chart and real-data files in `reports/figures/data/`). The README's numbers are copied by hand from the same run, so check them after a rerun.

## Results (test set, 15,000 drivers)

| Model | Poisson deviance | Gini [95% CI] | A/E | AUC, any claim |
|---|---|---|---|---|
| GLM, traditional factors | 0.268 | 0.284 [0.24, 0.32] | 1.02 | 0.676 |
| GLM, traditional + telematics | 0.227 | 0.560 [0.53, 0.59] | 1.01 | 0.801 |
| GLM + top 3 GBM interactions | 0.226 | 0.567 [0.54, 0.60] | 1.01 | 0.805 |
| LightGBM, GLM's 11 telematics features | 0.190 | 0.698 [0.67, 0.72] | 0.97 | 0.869 |
| LightGBM, all telematics fields | **0.173** | **0.742 [0.72, 0.77]** | 0.99 | **0.892** |

**Findings**

* **Telematics roughly doubles risk segmentation.** The filable GLM captures 60% of the total lift (+0.28 of +0.46). Of the GBM's further +0.18, +0.14 is model flexibility on the GLM's own features and +0.04 comes from the raw device fields the GLM leaves out. The top three GBM interactions add only +0.007 to the GLM.
* **Mileage dominates**, followed by share of days driven and credit score. Share of driving on Thursday ranks fifth. There is no behavioural reason for that, and it is the kind of feature to keep out of a filed plan.
* **Boosting breaks the balance property out of sample.** The GBM matches the training claim total but under-predicts validation claims by ×1.46, because it fits claim-free training drivers closely. A two-parameter Poisson recalibration on validation (intercept ×1.51, slope 1.01) fixes the level without changing the ranking.
* **Pure premium.** The Gini on claim dollars rises from 0.46 (traditional frequency and severity GLMs) to 0.78 (telematics GBMs for both frequency and severity, so the gain mixes the two). Severity is the harder half: Gamma deviance is 1.35 for a flat mean, 1.23 for a GLM and 1.03 for a GBM.
* **Pricing.** Indicated tier factors run from ×0.05 to ×3.71. Capped at 0.70 to 1.25, the plan discounts 81% of drivers and loses 19% of premium before an off-balance of ×1.23. A discount-only launch needs ×1.31.
* **Fairness.** Dropping sex and credit costs the traditional GLM 0.049 Gini (17% of its segmentation) but the telematics GBM only 0.010 (1.4%). A/E by sex stays near 1 without either factor. But 23% of drivers change tier, and telematics predicts sex with an AUC of 0.67.
* **Real data.** On 354 Irish fleet drivers with 62 claims, compared on one scale (rate ratio per doubling, fleet units converted to the synthetic set's), mileage (1.21, CI 0.91 to 1.74) and harsh braking (0.98, CI 0.87 to 1.08) sit below the synthetic effects (1.88 and 1.27). Effects of about 1.43 per SD or more are detectable with this sample. See the [data card](data/README.md#secondary-dataset-real-data-check-irish-fleet-telematics) for the caveats.

## Decisions the plan left open

| Choice | Decision and why |
|---|---|
| Model to file | The telematics GLM. Its relativities can be explained factor by factor. The GBM is the benchmark and the source of feature ideas, and it measures what the GLM leaves on the table. |
| What tiers are cut on | The telematics *relativity* (GBM ÷ traditional GLM), not total risk, so a driver isn't surcharged twice for something the base rate already prices. Cuts are validation quintiles. |
| Caps | 0.70 to 1.25 in 0.05 steps, with the off-balance reported, plus a discount-only alternative. |
| Exposure | Kept as the Poisson offset. Policy term was added as a rating factor after finding claims scale with exposure^1.87. The data has no contract-term field, so the term is read from days on risk; a filed plan would use the contracted term. |
| Contested factors | Every model is reported with and without sex and credit score. |

## How to run

Python 3.11 or later.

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

Outputs: `reports/results.json`, `reports/tables/*.csv`, `reports/figures/*.png` (light and `-dark` versions) with their chart data in `reports/figures/data/`, `reports/memo.md` and `site/index.html` (self-contained; open it directly).

## Limits

* The data is synthetic, and the real-data check fails to reproduce its main effects.
* There is no night-driving, phone-use or speed-versus-limit field, though real programs lean on all three.
* Claims and telematics come from the same period, so the score is concurrent, not a leading indicator.
* There is no retention model. Price changes alter who stays, and this project doesn't model that.
* The tier factors are not credibility-weighted.

## Data and licenses

* So, Boucher and Valdez, "Synthetic Dataset Generation of Driver Telematics," *Risks* 9(4), 58 (2021). Paper CC BY 3.0. The data is downloaded from the authors' page and not re-hosted.
* Murphy et al., Irish fleet telematics with claims, Mendeley Data (2024), CC BY 4.0. Downloaded, not re-hosted.

Code: MIT.
