# Corrections (1.1.0): design

Date: 2026-12-22 · Repos: `Exios66/telematics-risk`, then `Exios66/resume` · Approved by the owner

## Why

An audit re-ran the pipeline on the real data (965 of 981 results matched exactly) and found
defects worth fixing before anything new is built. Stages 2 to 4 (monitoring, uncertainty and
fairness intervals, batch scoring) follow separately and are not in this design.

## What changes

1. **Days-driven share.** `Annual.pct.driven` is days driven ÷ 365 (every value × 365 is a whole
   number), not a share of days insured, so a six-month driver tops out near 0.5 and scores as
   lower risk than an annual driver with the same habits. Models use a new derived column,
   `tm_days_driven_share` = `Annual.pct.driven × 365 / Duration`, capped at 1. The raw column stays in the
   schema and leaves the models.
2. **What driving data adds.** The +0.46 Gini "from telematics" compared a GLM without driving
   data to a boosted model with it, so it also counted boosting. Add a boosted model on
   traditional factors alone, tuned the same way. The headline becomes the like-for-like
   gain; the total stays, labelled as telematics *and* boosting.
3. **Reproducibility.** pandas' default float parser changed its last digit between versions,
   which moved one model's Gini by 0.003. Parse with `float_precision="round_trip"`, record
   every library that affects a number, and pin the run's versions in `requirements-run.txt`.
4. **Tests and CI.** Run the whole pipeline on the test fixture; run the browser tests in CI.
5. **Portfolio.** Refresh every figure and the wording around the headline, repair the
   out-of-date number checker, and pin the page to the new run.

## Constraints

* Every number comes from one full `make all`; none is tuned to a preferred result.
* No new data, model families or tier rules. Caps, credibility and cuts stay as they are.
* The fix order is fixed before the run; whatever the run gives is reported.

## Approaches considered

* **Days driven:** *a new derived column (chosen)* keeps the raw field honest in the data card.
  Overwriting it in place is smaller but leaves one name with two meanings. Relabelling only
  would leave six-month drivers mis-scored.
* **Headline:** *like-for-like within the boosted model (chosen)*, with the GLM's gain beside it.
  Quoting the total alone repeats the error; quoting only the GLM hides the benchmark.
* **Reproducibility:** *exact parsing plus pinned versions (chosen).* Pins alone leave the result
  hostage to them; exact parsing alone leaves other libraries free to drift.
