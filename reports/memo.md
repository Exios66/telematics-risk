# Memo: what a telematics score is worth to the UBI program

**To:** Head of Personal Auto Pricing · **From:** Jack J. Burleson · **Re:** Telematics risk tiers

**Bottom line.** Driving data roughly doubles how well we can rank drivers by claim risk. A filable GLM with telematics terms captures 61% of the total gain available from driving data and a more flexible model together. The score supports a five-tier UBI factor capped at 0.70 to 1.25. That factor only works if we rebalance the base rate: as designed, it gives 80% of drivers a discount and loses 17% of premium before rebalancing.

## What we found

* **Lift.** On held-out drivers, the Gini (how well a model ranks risk; 0 is random) rises from 0.28 on traditional factors to 0.56 for the telematics GLM and 0.74 for a gradient-boosted model. The same boosted model without driving data scores 0.34, so driving data itself is worth +0.40 there (95% interval 0.37 to 0.45) and +0.28 in the GLM. Predictions are calibrated overall (0.99 actual-to-expected claims) and in the two riskiest deciles, which hold 78% of claims (0.95 to 1.06). The other eight deciles range from 0.48 to 2.87 on 3 to 48 claims each, too few to price on one by one.
* **What drives it.** Mileage dominates, followed by share of insured days driven and policy term. Most of the GBM's extra lift over the GLM comes from flexibility on the same features, not new ones. The top three interactions add only +0.003 to the GLM.
* **One feature to keep out.** Share of driving on Thursday ranks number 6 in importance. It has no behavioural rationale and is almost certainly an artifact of the synthetic data. It should not be filed, whatever it does to a holdout metric.

## What it means for price

* **Tiers.** Tiers are cut on the *telematics relativity*: what telematics adds beyond the traditional rate, so no driver is charged twice for the same risk. Indicated factors run from ×0.07 to ×3.71, far beyond anything a regulator or our marketing team would accept. We file 0.70 to 1.25.
* **Off-balance.** With most drivers discounted, revenue neutrality needs ×1.20 on the UBI base rate. After that, Tier 1–3 drivers pay ×0.84 of today's rate, Tier 4 ×0.96 and Tier 5 ×1.50. A discount-only launch needs +28% on the base rate, and that increase also lands on non-enrolled drivers.
* **Better, not perfect.** The spread of loss ratios across tiers narrows from 3.56 to 2.33.
* **Credibility and what we would file.** Bühlmann-Straub credibility weighs each tier's own experience against the model's prediction, from 0.15 for the tier with the fewest expected claims to 0.93 for the one with the most; after the caps it changes the filed factor for Tier 4 (×0.75 → ×0.80). Tiered on the explainable telematics GLM instead of the GBM, 49% of drivers keep their tier (90% within one), and the tiered plan's claim-frequency Gini falls from 0.70 to 0.54 before the caps (0.51 to 0.44 at the filed factors). That is the price of a plan we can defend factor by factor.

## Fairness and regulation

Removing sex and credit score costs the traditional plan 17% of its segmentation, but the telematics model only 0.9%. So driving data can stand in for credit when *ranking* drivers, but not when pricing the lowest scores: without credit, claims from drivers scoring under 700 run at 1.54 [1.31, 1.80] times what the filed model expects. Where a state bans credit, we should plan for that gap. Without either factor there is no evidence of mispricing by sex (GBM A/E 0.97 [0.87, 1.09] for women, 0.98 [0.88, 1.08] for men). With every factor in it, the model we would file has none of 15 groups by sex, age, region and credit score out of line. But 23% of drivers change tier, and the telematics fields still predict sex with an AUC of 0.67. We should monitor outcomes by group, as the NAIC AI bulletin and Colorado SB21-169 expect.

## Running it

The filed plan is saved as readable rating tables, and one command prices a file of drivers. A second checks each period for calibration, ranking, input drift and tier changes. A plain 0.90 to 1.10 tolerance band would raise a false alarm in 99.9% of periods this size; ours allows for claim volume and does so in 3.0%. The trade-off is that Tier 1 has too few claims (16 expected) to confirm its discount in one period.

## Caveats and next steps

1. **The data is synthetic** and cleaner than ours will be. A check on real fleet data (354 drivers, 62 claims) did *not* reproduce the mileage or harsh-event effects (compared per doubling, in common units), though the fleet differs from personal auto in ways that mute them. We should re-fit every factor on our own policy-years before filing.
2. **Claims do not scale with time on risk** in this data (exponent 1.87). We should check our exposure base before trusting any per-year rate.
3. **Self-selection.** Safe drivers enroll first. Judge the program against matched non-enrolled drivers, not the whole book.
4. **To build next:** night driving, phone use and speeding relative to the limit; a prior-period score that predicts next-period claims; and a retention model alongside the loss model.

*Every figure in this memo is generated by the pipeline in the repository (`make all`). Intended use, limits and the monitoring plan are in the [model card](https://github.com/Exios66/telematics-risk/blob/main/reports/model_card.md).*
