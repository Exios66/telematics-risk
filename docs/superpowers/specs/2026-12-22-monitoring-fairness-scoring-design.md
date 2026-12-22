# Monitoring, fairness intervals and scoring: design

Date: 2026-12-22 · Stages 2 to 4 of the roadmap in the corrections design · Ships in 1.1.0

## Rules, fixed before any result was seen

* **A/E alert.** A cell (tier or driver group) goes to review only if its actual-to-expected is
  outside 0.90 to 1.10 *and* its exact Poisson interval excludes 1. The intervals share a 5%
  error rate across every cell in the review (Bonferroni). Outside the band with an interval that
  includes 1 reads "too few claims to tell", which is not a pass.
* **Gini alert.** A drop of more than 0.05 from the baseline, and the period's 95% bootstrap
  interval lies below the baseline. *Changed during the build:* the drop must also beat the noise
  in the baseline Gini, because that is an estimate too. In resampled 3,000-driver periods with no
  change, false alarms fell from 5.7% to 4.0%; at 15,000 drivers both rules gave 2.7%.
* **Input drift.** PSI above 0.25 on baseline deciles, and above the 99th percentile that chance
  alone gives at that sample size.
* **Tier migration.** More than 10% of drivers present in both periods change tier.
* **Baseline** is the validation sample that set the tiers; the test set is the first "period".
  Both are random draws from one population, so any alert there is a false alarm.
* Groups: sex, age (16-24, 25-34, 35-44, 45-54, 55-64, 65+), region, credit score (<700,
  700-749, 750-799, 800-849, 850+).

## Pieces

* `rating_plan.py`: the filed GLM as rating tables (one curve or level table per factor), the
  feature caps, tier edges, filed factors and monitoring baseline, in `reports/filed_plan.json`.
  JSON rather than a pickle: readable factor by factor, and loading it cannot run code.
* `python -m telematics_risk.score DRIVERS.csv`: score, tier, factor and expected claims per
  driver. A row that cannot be priced gets a reason, never a silent default, and exit code 1.
* `python -m telematics_risk.monitor PERIOD.csv [--previous LAST.csv]`: the alerts above.
  Exit code 1 if anything needs review.
* `fairness.ae_table`: actual-to-expected with intervals for every group, model and variant; a
  paired bootstrap interval on the Gini lost without sex and credit.

## Left out

Retention, night driving and next-period prediction: this data has one period per driver, no
renewals and no time of night.
