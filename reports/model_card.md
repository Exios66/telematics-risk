# Model card: telematics UBI frequency model

This card covers two models from one pipeline run. The **filed model** is the one a rating plan would use. The **benchmark** measures how much the filed model leaves on the table. Each number below says which model it describes. Every result is generated from the run (`make all`); the [case study](https://exios66.github.io/telematics-risk/) and the [memo](https://github.com/Exios66/telematics-risk/blob/main/reports/memo.md) use the same figures.

## Model details

| | Filed model | Benchmark |
|---|---|---|
| **Type** | Poisson GLM, log link, log-exposure offset (statsmodels) | LightGBM, Poisson objective, same offset, monotone constraints |
| **Inputs** | 10 traditional rating factors plus policy term, and an 11-term telematics block (splines on mileage, usage pattern and harsh events) | The same traditional factors plus 39 device fields, with mileage and days driven put on an insured-time basis |
| **UBI score** | The telematics block's product of relativities, normalized to average 1.0 over validation drivers weighted by traditional expected claims | GBM ÷ traditional GLM prediction, normalized to average 1.0 over validation drivers weighted by traditional expected claims |
| **Calibration** | Maximum likelihood (balance holds on train) | Two-parameter Poisson recalibration on validation (intercept ×1.51, slope 1.02) |

Run settings: run on 2026-12-22 with python 3.13.18, numpy 2.5.3, pandas 3.0.5, statsmodels 0.15.0, lightgbm 4.7.0, scikit-learn 1.10.0, scipy 1.18.1, shap 0.54.1; seed 20261130, 1,000 bootstrap draws, a 70/15/15 split stratified on having a claim (70,000 / 15,000 / 15,000 policies). The data file's SHA-256 starts `558a9f7a5d18`.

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
| Poisson deviance | 0.227 | 0.174 | 0.268 |

The filed model captures 61% of the benchmark's lift over the traditional plan. That lift (+0.46) mixes two things: boosting on traditional factors alone reaches 0.34 (+0.05), and driving data adds the other +0.40.

## Pricing

* **Tiers** are validation quintiles of each model's UBI score. Indicated factors are credibility-weighted (Bühlmann-Straub, complement = the model's predicted tier factor), then rounded to 0.05 and capped at 0.70 to 1.25.
* **Filed model's plan:** factors ×0.70, ×0.70, ×0.75, ×1.20, ×1.25 for Tiers 1 to 5 (credibility weights 0.18 to 0.83). It discounts 60% of drivers and needs a ×1.08 base-rate off-balance to stay revenue-neutral.
* **Benchmark's plan:** factors ×0.70, ×0.70, ×0.70, ×0.80, ×1.25 (weights 0.15 to 0.93), discounting 80% with a ×1.20 off-balance.
* The two tierings agree for 49% of drivers (90% within one tier). Priced at their credibility-weighted factors on the traditional frequency (not the full premium), the benchmark's tiers reach a claim-frequency Gini of 0.70 and the filed model's 0.54; at the capped filed factors, 0.51 and 0.44.

## Fairness

Every model was refit without sex, without credit score, and without both.

| Without sex and credit | Filed model | Benchmark | Traditional plan |
|---|---|---|---|
| Gini lost | 0.018 (3.2%) | 0.007 (0.9%) | 0.049 (17%) |
| Paired 95% interval | 0.010 to 0.026 | 0.000 to 0.014 | 0.027 to 0.069 |
| A/E, women | 0.98 [0.87, 1.09] | 0.97 [0.87, 1.09] | 1.00 [0.89, 1.12] |
| A/E, men | 1.05 [0.95, 1.17] | 0.98 [0.88, 1.08] | 1.04 [0.94, 1.15] |
| Drivers changing UBI tier | 5% | 23% | – |

The filed model with all its factors, by group (test set, exact 95% Poisson intervals):

| Group | Drivers | Claims | A/E |
|---|---|---|---|
| Sex: Female | 6,907 | 308 | 0.98 [0.87, 1.09] |
| Sex: Male | 8,093 | 370 | 1.05 [0.94, 1.16] |
| Age: 16-24 | 410 | 32 | 0.86 [0.59, 1.21] |
| Age: 25-34 | 2,159 | 142 | 1.13 [0.95, 1.33] |
| Age: 35-44 | 2,605 | 141 | 1.05 [0.88, 1.24] |
| Age: 45-54 | 3,312 | 170 | 0.99 [0.84, 1.14] |
| Age: 55-64 | 3,081 | 109 | 0.93 [0.76, 1.12] |
| Age: 65+ | 3,433 | 84 | 1.03 [0.82, 1.27] |
| Region: Rural | 3,290 | 127 | 1.10 [0.91, 1.31] |
| Region: Urban | 11,710 | 551 | 1.00 [0.91, 1.08] |
| Credit score: Under 700 | 1,850 | 158 | 1.07 [0.91, 1.25] |
| Credit score: 700-749 | 1,349 | 99 | 1.13 [0.92, 1.38] |
| Credit score: 750-799 | 2,270 | 120 | 1.00 [0.83, 1.20] |
| Credit score: 800-849 | 5,127 | 188 | 0.93 [0.80, 1.07] |
| Credit score: 850+ | 4,404 | 113 | 1.02 [0.84, 1.22] |

None of the 15 intervals misses 1.00. The small groups have wide intervals, so this shows no evidence of mispricing rather than proof of none.

**Known gap without credit.** Refit without sex and credit, the filed model under-predicts claims from drivers with credit scores under 700 (A/E 1.54 [1.31, 1.80]) and over-predicts for scores of 850 and up (0.80 [0.66, 0.96]). The benchmark's figure under 700 is 1.22 [1.04, 1.43] and the traditional plan's 1.61 [1.37, 1.88].

The telematics fields predict sex with an AUC of 0.67 and explain 0.19 of the variance in credit score. Removing a column does not remove its proxies, so outcomes need monitoring by group. The filed model's low tier migration is structural, not evidence that it is fairer: its tier depends only on its telematics terms, while the benchmark's tier is a ratio to a traditional plan that itself changes when the factors are removed.

## Limitations

* The data is synthetic, and the real-data check does not reproduce its main effects.
* There is no night-driving, phone-use or speed-versus-limit field.
* Claims scale with exposure to the power 1.87, not 1, so per-year rates depend on the exposure base. Policy term is read from days on risk, not from a contract field.
* Share of driving on Thursday ranks number 6 in the benchmark's importance, with no behavioural rationale. Terms like it stay out of a filing.
* There is no retention model, and early enrollees self-select.

## Monitoring plan

`python -m telematics_risk.monitor` runs these checks on a period's drivers against the validation sample that set the tiers. The thresholds are proposed starting points, not tuned values.

| What | Trigger for review |
|---|---|
| Actual-to-expected, by tier, sex, age, region and credit | Outside 0.90 to 1.10, and the exact Poisson interval, adjusted for the number of cells, excludes 1.00 |
| Gini of the filed model | Drops by more than 0.05 from the baseline, and by more than chance explains given both samples |
| Tier migration at renewal | More than 10% of renewing drivers change tier |
| Drift in any telematics input | Population stability index above 0.25, and above what chance gives in a small period |
| Enrollment mix | Enrolled vs. matched non-enrolled drivers, to measure self-selection (not automated: this data has no non-enrolled drivers) |

Review cadence: quarterly.

Simulated on periods of 15,000 drivers with a correct model, the actual-to-expected rule raises a false alarm in 3.0% of periods; the band alone would in 99.9%. It catches a 25% rise in Tier 5 91% of the time, but a doubling in Tier 1 (16 expected claims) only 67%. On the test set it sent none of 33 checks to review and found too few claims to judge 4.

## Regulatory context

This card is not a compliance claim. It lists questions that current rules raise and where this repository answers them.

* **NAIC Model Bulletin on the Use of AI Systems by Insurers (December 2023).** It expects a written governance program, documentation, testing for unfair discrimination, and oversight of third-party data. Here: this card, the generated memo and case study, the fairness refits and proxy tests, and a reproducible pipeline with checksum-verified data.
* **Colorado SB21-169.** It requires insurers that use external consumer data and algorithms to test them for unfairly discriminatory outcomes. Here: actual-to-expected and tier mix by sex with and without the contested factors, and the proxy AUC and R². A real program would add the protected classes its regulator specifies, which this data does not record.
* **Rate standards.** Rates must not be excessive, inadequate or unfairly discriminatory. Here: the filed model is a GLM whose relativities can be read factor by factor, the indicated factors are credibility-weighted, and the off-balance keeps the plan revenue-neutral.
