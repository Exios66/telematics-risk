# Model card: telematics UBI frequency model

This card covers two models from one pipeline run. The **filed model** is the one a rating plan would use. The **benchmark** measures how much the filed model leaves on the table. Each number below says which model it describes. Every result is generated from the run (`make all`); the [case study](https://github.com/Exios66/telematics-risk) and the [memo](https://github.com/Exios66/telematics-risk/blob/main/reports/memo.md) use the same figures.

## Model details

| | Filed model | Benchmark |
|---|---|---|
| **Type** | Poisson GLM, log link, log-exposure offset (statsmodels) | LightGBM, Poisson objective, same offset, monotone constraints |
| **Inputs** | 10 traditional rating factors plus policy term, and an 11-term telematics block (splines on mileage, usage pattern and harsh events) | The same traditional factors plus 38 raw device fields |
| **UBI score** | The telematics block's product of relativities, normalized to average 1.0 over validation drivers weighted by traditional expected claims | GBM ÷ traditional GLM prediction, normalized to average 1.0 over validation drivers weighted by traditional expected claims |
| **Calibration** | Maximum likelihood (balance holds on train) | Two-parameter Poisson recalibration on validation (intercept ×1.51, slope 1.01) |

Run settings: run on 2026-12-01 with python 3.13.18, numpy 2.5.3, pandas 3.0.5, statsmodels 0.15.0, lightgbm 4.7.0; seed 20261130, 1,000 bootstrap draws, a 70/15/15 split stratified on having a claim (70,000 / 15,000 / 15,000 policies). The data file's SHA-256 starts `558a9f7a5d18`.

## Intended use

* Research on how far telematics should move a personal-auto UBI price beyond the traditional rating factors.
* Designing tier structures, caps and off-balance for a filing, and deciding which telematics terms are worth filing.
* Driver feedback ("your mileage and braking moved your score"), built from the filed model's per-input relativities.

## Out of scope

* **Pricing real drivers.** The training data is synthetic. Every factor must be refit on the insurer's own policy-years before any filing.
* **Any adverse action on an individual**, such as a cancellation or a surcharge, taken from this model's output.
* **Commercial fleets**, and any line other than personal auto.
* **Leading-indicator use.** Claims and telematics come from the same period, so the score is concurrent, not predictive of next year.

## Data

* **Training:** So, Boucher and Valdez (2021), 100,000 synthetic policies emulating a Canadian UBI program; 95.7% have no claim. Synthetic, so it is more predictable than real claims data.
* **Real-data check:** Irish fleet telematics (Murphy et al., 2024), 354 commercial drivers with 62 at-fault claims. It does not reproduce the synthetic mileage and harsh-event effects. See the [data card](https://github.com/Exios66/telematics-risk/blob/main/data/README.md).

## Performance (test set)

| | Filed model | Benchmark | Traditional plan |
|---|---|---|---|
| Gini | 0.56 | 0.74 | 0.28 |
| Actual-to-expected | 1.01 | 0.99 | – |
| Poisson deviance | 0.227 | 0.173 | 0.268 |

The filed model captures 60% of the benchmark's lift over the traditional plan.

## Pricing

* **Tiers** are validation quintiles of each model's UBI score. Indicated factors are credibility-weighted (Bühlmann-Straub, complement = the model's predicted tier factor), then rounded to 0.05 and capped at 0.70 to 1.25.
* **Filed model's plan:** factors ×0.70, ×0.70, ×0.70, ×1.15, ×1.25 for Tiers 1 to 5 (credibility weights 0.12 to 0.78). It discounts 60% of drivers and needs a ×1.09 base-rate off-balance to stay revenue-neutral.
* **Benchmark's plan:** factors ×0.70, ×0.70, ×0.70, ×0.75, ×1.25 (weights 0.12 to 0.92), discounting 81% with a ×1.21 off-balance.
* The two tierings agree for 49% of drivers (90% within one tier). Priced at their credibility-weighted factors on the traditional frequency (not the full premium), the benchmark's tiers reach a claim-frequency Gini of 0.70 and the filed model's 0.54; at the capped filed factors, 0.52 and 0.43.

## Fairness

Every model was refit without sex, without credit score, and without both.

| Without sex and credit | Filed model | Benchmark | Traditional plan |
|---|---|---|---|
| Gini lost | 0.018 (3.3%) | 0.010 (1.4%) | 0.049 (17%) |
| A/E, women · men | 0.98 · 1.05 | 0.98 · 0.98 | 1.00 · 1.04 |
| Drivers changing UBI tier | 5% | 23% | – |

The telematics fields predict sex with an AUC of 0.67 and explain 0.18 of the variance in credit score. Removing a column does not remove its proxies, so outcomes need monitoring by group. The filed model's low tier migration is structural, not evidence that it is fairer: its tier depends only on its telematics terms, while the benchmark's tier is a ratio to a traditional plan that itself changes when the factors are removed.

## Limitations

* The data is synthetic, and the real-data check does not reproduce its main effects.
* There is no night-driving, phone-use or speed-versus-limit field.
* Claims scale with exposure to the power 1.87, not 1, so per-year rates depend on the exposure base. Policy term is read from days on risk, not from a contract field.
* Share of driving on Thursday ranks number 5 in the benchmark's importance, with no behavioural rationale. Terms like it stay out of a filing.
* There is no retention model, and early enrollees self-select.

## Monitoring plan (proposed)

These thresholds are a proposed starting point for review, not tuned values.

| What | Trigger for review |
|---|---|
| Actual-to-expected, by tier and by sex | Outside 0.90 to 1.10 |
| Gini of the filed model | Drops by more than 0.05 from this run |
| Tier migration at renewal | More than 10% of renewing drivers change tier |
| Drift in any telematics input | Population stability index above 0.25 |
| Enrollment mix | Enrolled vs. matched non-enrolled drivers, to measure self-selection |

Review cadence: quarterly.

## Regulatory context

This card is not a compliance claim. It lists questions that current rules raise and where this repository answers them.

* **NAIC Model Bulletin on the Use of AI Systems by Insurers (December 2023).** It expects a written governance program, documentation, testing for unfair discrimination, and oversight of third-party data. Here: this card, the generated memo and case study, the fairness refits and proxy tests, and a reproducible pipeline with checksum-verified data.
* **Colorado SB21-169.** It requires insurers that use external consumer data and algorithms to test them for unfairly discriminatory outcomes. Here: actual-to-expected and tier mix by sex with and without the contested factors, and the proxy AUC and R². A real program would add the protected classes its regulator specifies, which this data does not record.
* **Rate standards.** Rates must not be excessive, inadequate or unfairly discriminatory. Here: the filed model is a GLM whose relativities can be read factor by factor, the indicated factors are credibility-weighted, and the off-balance keeps the plan revenue-neutral.
