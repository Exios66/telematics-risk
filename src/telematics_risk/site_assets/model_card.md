# Model card: telematics UBI frequency model

This card covers two models from one pipeline run. The **filed model** is the one a rating plan would use. The **benchmark** measures how much the filed model leaves on the table. Each number below says which model it describes. Every result is generated from the run (`make all`); the [case study]([[pages_url]]) and the [memo]([[repo]]/blob/main/reports/memo.md) use the same figures.

## Model details

| | Filed model | Benchmark |
|---|---|---|
| **Type** | Poisson GLM, log link, log-exposure offset (statsmodels) | LightGBM, Poisson objective, same offset, monotone constraints |
| **Inputs** | 10 traditional rating factors plus policy term, and an 11-term telematics block (splines on mileage, usage pattern and harsh events) | The same traditional factors plus 39 device fields, with mileage and days driven put on an insured-time basis |
| **UBI score** | The telematics block's product of relativities, normalized to average 1.0 over validation drivers weighted by traditional expected claims | GBM ÷ traditional GLM prediction, normalized to average 1.0 over validation drivers weighted by traditional expected claims |
| **Calibration** | Maximum likelihood (balance holds on train) | Two-parameter Poisson recalibration on validation (intercept ×[[cal_factor]], slope [[cal_slope]]) |

Run settings: run on [[run_date]] with [[versions]]; seed [[run_seed]], [[n_boot]] bootstrap draws, a [[split_text]] split stratified on having a claim ([[n_train]] / [[n_val]] / [[n_test]] policies). The data file's SHA-256 starts `[[data_sha]]`.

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

* **Training:** So, Boucher and Valdez (2021), [[n_pol]] synthetic policies emulating a Canadian UBI program; [[zero_share]] have no claim. Synthetic, so it is more predictable than real claims data.
* **Real-data check:** Irish fleet telematics (Murphy et al., 2024), [[rd_drivers]] commercial drivers with [[rd_claims]] at-fault claims. It does not reproduce the synthetic mileage and harsh-event effects. See the [data card]([[repo]]/blob/main/data/README.md).

## Performance (test set)

| | Filed model | Benchmark | Traditional plan |
|---|---|---|---|
| Gini | [[g_tel]] | [[g_gbm]] | [[g_trad]] |
| Actual-to-expected | [[ae_glm]] | [[ae_gbm]] | – |
| Poisson deviance | [[dev_tel]] | [[dev_gbm]] | [[dev_trad]] |

The filed model captures [[glm_share_of_lift]] of the benchmark's lift over the traditional plan. That lift (+[[lift_gbm]]) mixes two things: boosting on traditional factors alone reaches [[g_gbm_trad]] (+[[lift_boost]]), and driving data adds the other +[[lift_tm]].

## Pricing

* **Tiers** are validation quintiles of each model's UBI score. Indicated factors are credibility-weighted (Bühlmann-Straub, complement = the model's predicted tier factor), then rounded to [[step_text]] and capped at [[caps_text]].
* **Filed model's plan:** factors [[glm_filed]] for Tiers 1 to 5 (credibility weights [[glm_z_lo]] to [[glm_z_hi]]). It discounts [[glm_share_disc]] of drivers and needs a ×[[glm_off_balance]] base-rate off-balance to stay revenue-neutral.
* **Benchmark's plan:** factors [[gbm_filed]] (weights [[cred_z_lo]] to [[cred_z_hi]]), discounting [[share_disc]] with a ×[[off_balance]] off-balance.
* The two tierings agree for [[glm_same_tier]] of drivers ([[glm_within_one]] within one tier). Priced at their credibility-weighted factors on the traditional frequency (not the full premium), the benchmark's tiers reach a claim-frequency Gini of [[gini_tiered_gbm]] and the filed model's [[gini_tiered_glm]]; at the capped filed factors, [[gini_filed_gbm]] and [[gini_filed_glm]].

## Fairness

Every model was refit without sex, without credit score, and without both.

| Without sex and credit | Filed model | Benchmark | Traditional plan |
|---|---|---|---|
| Gini lost | [[lost_glm]] ([[lost_glm_pct]]) | [[lost_gbm]] ([[lost_gbm_pct]]) | [[lost_trad]] ([[lost_trad_pct]]) |
| Paired 95% interval | [[lost_glm_ci]] | [[lost_gbm_ci]] | [[lost_trad_ci]] |
| A/E, women | [[ae_fem_glm_nosex_ci]] | [[ae_fem_gbm_nosex_ci]] | [[ae_fem_trad_nosex_ci]] |
| A/E, men | [[ae_male_glm_nosex_ci]] | [[ae_male_gbm_nosex_ci]] | [[ae_male_trad_nosex_ci]] |
| Drivers changing UBI tier | [[glm_migration]] | [[migration]] | – |

The filed model with all its factors, by group (test set, exact 95% Poisson intervals):

| Group | Drivers | Claims | A/E |
|---|---|---|---|
[[group_rows_md]]

[[grp_out_all_cap]] of the [[grp_n]] intervals misses 1.00. The small groups have wide intervals, so this shows no evidence of mispricing rather than proof of none.

**Known gap without credit.** Refit without sex and credit, the filed model under-predicts claims from drivers with credit scores under 700 (A/E [[ae_low_glm_ci]]) and over-predicts for scores of 850 and up ([[ae_high_glm_ci]]). The benchmark's figure under 700 is [[ae_low_gbm_ci]] and the traditional plan's [[ae_low_trad_ci]].

The telematics fields predict sex with an AUC of [[sex_auc_tm]] and explain [[credit_r2_tm]] of the variance in credit score. Removing a column does not remove its proxies, so outcomes need monitoring by group. The filed model's low tier migration is structural, not evidence that it is fairer: its tier depends only on its telematics terms, while the benchmark's tier is a ratio to a traditional plan that itself changes when the factors are removed.

## Limitations

* The data is synthetic, and the real-data check does not reproduce its main effects.
* There is no night-driving, phone-use or speed-versus-limit field.
* Claims scale with exposure to the power [[elasticity]], not 1, so per-year rates depend on the exposure base. Policy term is read from days on risk, not from a contract field.
* Share of driving on Thursday ranks number [[thu_rank]] in the benchmark's importance, with no behavioural rationale. Terms like it stay out of a filing.
* There is no retention model, and early enrollees self-select.

## Monitoring plan

`python -m telematics_risk.monitor` runs these checks on a period's drivers against the validation sample that set the tiers. The thresholds are proposed starting points, not tuned values.

| What | Trigger for review |
|---|---|
| Actual-to-expected, by tier, sex, age, region and credit | Outside [[mon_ae_lo]] to [[mon_ae_hi]], and the exact Poisson interval, adjusted for the number of cells, excludes 1.00 |
| Gini of the filed model | Drops by more than [[mon_gini_drop]] from the baseline, and by more than chance explains given both samples |
| Tier migration at renewal | More than [[mon_migration]] of renewing drivers change tier |
| Drift in any telematics input | Population stability index above [[mon_psi]], and above what chance gives in a small period |
| Enrollment mix | Enrolled vs. matched non-enrolled drivers, to measure self-selection (not automated: this data has no non-enrolled drivers) |

Review cadence: [[mon_cadence]].

Simulated on periods of [[mon_drivers]] drivers with a correct model, the actual-to-expected rule raises a false alarm in [[mon_fa_rule]] of periods; the band alone would in [[mon_fa_fixed]]. It catches a 25% rise in Tier 5 [[mon_t5_quarter]] of the time, but a doubling in Tier 1 ([[mon_t1_claims]] expected claims) only [[mon_t1_double]]. On the test set it sent [[mon_n_review]] of [[mon_n_checks]] checks to review and found too few claims to judge [[mon_n_few]].

## Regulatory context

This card is not a compliance claim. It lists questions that current rules raise and where this repository answers them.

* **NAIC Model Bulletin on the Use of AI Systems by Insurers (December 2023).** It expects a written governance program, documentation, testing for unfair discrimination, and oversight of third-party data. Here: this card, the generated memo and case study, the fairness refits and proxy tests, and a reproducible pipeline with checksum-verified data.
* **Colorado SB21-169.** It requires insurers that use external consumer data and algorithms to test them for unfairly discriminatory outcomes. Here: actual-to-expected and tier mix by sex with and without the contested factors, and the proxy AUC and R². A real program would add the protected classes its regulator specifies, which this data does not record.
* **Rate standards.** Rates must not be excessive, inadequate or unfairly discriminatory. Here: the filed model is a GLM whose relativities can be read factor by factor, the indicated factors are credibility-weighted, and the off-balance keeps the plan revenue-neutral.
