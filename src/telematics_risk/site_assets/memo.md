# Memo: what a telematics score is worth to the UBI program

**To:** Head of Personal Auto Pricing · **From:** [[author]] · **Re:** Telematics risk tiers

**Bottom line.** Driving data roughly doubles how well we can rank drivers by claim risk. A filable GLM with telematics terms captures [[glm_share_of_lift]] of the total gain available from driving data and a more flexible model together. The score supports a five-tier UBI factor capped at 0.70 to 1.25. That factor only works if we rebalance the base rate: as designed, it gives [[share_disc]] of drivers a discount and loses [[prem_change]] of premium before rebalancing.

## What we found

* **Lift.** On held-out drivers, the Gini (how well a model ranks risk; 0 is random) rises from [[g_trad]] on traditional factors to [[g_tel]] for the telematics GLM and [[g_gbm]] for a gradient-boosted model. The same boosted model without driving data scores [[g_gbm_trad]], so driving data itself is worth +[[lift_tm]] there (95% interval [[lift_tm_lo]] to [[lift_tm_hi]]) and +[[lift_tel]] in the GLM. Predictions are calibrated overall ([[ae_gbm]] actual-to-expected claims) and in the two riskiest deciles, which hold [[dec_top_claims]] of claims ([[dec_top_ae_lo]] to [[dec_top_ae_hi]]). The other eight deciles range from [[dec_rest_ae_lo]] to [[dec_rest_ae_hi]] on [[dec_rest_claims_lo]] to [[dec_rest_claims_hi]] claims each, too few to price on one by one.
* **What drives it.** Mileage dominates, followed by [[shap_2]] and [[shap_3]]. Most of the GBM's extra lift over the GLM comes from flexibility on the same features, not new ones. The top three interactions add only +[[lift_int]] to the GLM.
* **One feature to keep out.** Share of driving on Thursday ranks number [[thu_rank]] in importance. It has no behavioural rationale and is almost certainly an artifact of the synthetic data. It should not be filed, whatever it does to a holdout metric.

## What it means for price

* **Tiers.** Tiers are cut on the *telematics relativity*: what telematics adds beyond the traditional rate, so no driver is charged twice for the same risk. Indicated factors run from ×[[ind_lo]] to ×[[ind_hi]], far beyond anything a regulator or our marketing team would accept. We file 0.70 to 1.25.
* **Off-balance.** With most drivers discounted, revenue neutrality needs ×[[off_balance]] on the UBI base rate. After that, [[eff_text]]. A discount-only launch needs +[[off_disc_pct]] on the base rate, and that increase also lands on non-enrolled drivers.
* **Better, not perfect.** The spread of loss ratios across tiers narrows from [[lr_before]] to [[lr_after]].
* **Credibility and what we would file.** Bühlmann-Straub credibility weighs each tier's own experience against the model's prediction, from [[cred_z_lo]] for the tier with the fewest expected claims to [[cred_z_hi]] for the one with the most; after the caps it changes the filed factor for [[cred_moved]]. Tiered on the explainable telematics GLM instead of the GBM, [[glm_same_tier]] of drivers keep their tier ([[glm_within_one]] within one), and the tiered plan's claim-frequency Gini falls from [[gini_tiered_gbm]] to [[gini_tiered_glm]] before the caps ([[gini_filed_gbm]] to [[gini_filed_glm]] at the filed factors). That is the price of a plan we can defend factor by factor.

## Fairness and regulation

Removing sex and credit score costs the traditional plan [[lost_trad_pct]] of its segmentation, but the telematics model only [[lost_gbm_pct]]. So driving data can stand in for credit when *ranking* drivers, but not when pricing the lowest scores: without credit, claims from drivers scoring under 700 run at [[ae_low_glm_ci]] times what the filed model expects. Where a state bans credit, we should plan for that gap. Without either factor there is no evidence of mispricing by sex (GBM A/E [[ae_fem_gbm_nosex_ci]] for women, [[ae_male_gbm_nosex_ci]] for men). With every factor in it, the model we would file has [[grp_family_all]] of [[grp_n]] groups by sex, age, region and credit score out of line. But [[migration]] of drivers change tier, and the telematics fields still predict sex with an AUC of [[sex_auc_tm]]. We should monitor outcomes by group, as the NAIC AI bulletin and Colorado SB21-169 expect.

## Running it

The filed plan is saved as readable rating tables, and one command prices a file of drivers. A second checks each period for calibration, ranking, input drift and tier changes. A plain [[mon_ae_lo]] to [[mon_ae_hi]] tolerance band would raise a false alarm in [[mon_fa_fixed]] of periods this size; ours allows for claim volume and does so in [[mon_fa_rule]]. The trade-off is that Tier 1 has too few claims ([[mon_t1_claims]] expected) to confirm its discount in one period.

## Caveats and next steps

1. **The data is synthetic** and cleaner than ours will be. A check on real fleet data ([[rd_drivers]] drivers, [[rd_claims]] claims) did *not* reproduce the mileage or harsh-event effects (compared per doubling, in common units), though the fleet differs from personal auto in ways that mute them. We should re-fit every factor on our own policy-years before filing.
2. **Claims do not scale with time on risk** in this data (exponent [[elasticity]]). We should check our exposure base before trusting any per-year rate.
3. **Self-selection.** Safe drivers enroll first. Judge the program against matched non-enrolled drivers, not the whole book.
4. **To build next:** night driving, phone use and speeding relative to the limit; a prior-period score that predicts next-period claims; and a retention model alongside the loss model.

*Every figure in this memo is generated by the pipeline in the repository (`make all`). Intended use, limits and the monitoring plan are in the [model card]([[model_card_url]]).*
