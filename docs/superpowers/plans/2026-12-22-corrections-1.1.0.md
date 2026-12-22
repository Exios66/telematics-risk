# Corrections (1.1.0) Implementation Plan

> **For agentic workers:** implement task by task with superpowers:executing-plans.

**Goal:** Fix the audit's defects, re-run everything once, and publish matching numbers in both repos.

**Architecture:** One derived feature replaces a raw one; one extra model joins the pipeline and
its lift table; the generated page, memo and model card follow from `results.json`.

**Tech Stack:** Python, statsmodels, LightGBM, pytest, Playwright, CircleCI; Quarto in `resume`.

**Spec:** `docs/superpowers/specs/2026-12-22-corrections-1.1.0-design.md`

## Global Constraints

- Python >= 3.10, ruff clean; tests never download data.
- Generated files come from the run, never by hand. README numbers are pinned by a test.
- `resume` follows its own `AGENTS.md`, including no session links or co-author trailers.

## Review Focus

- A driver whose days ÷ insured days exceeds 1 is capped at 1.
- A six-month and an annual driver with the same habits get the same share.
- `--fast` runs without a CV table for either boosted model.
- No text credits the whole +0.46 to driving data.
- The panel's inputs, presets and tiers still match the pipeline after the rename.

## Tasks

- [ ] **1. Days-driven share.** `features.DAYS_SHARE = "tm_days_driven_share"`, derived in
  `add_derived`; swapped in for the raw field in `gbm_features`, `CURATED_TELEMATICS`,
  `TELEMATICS_TERMS`, `glm_score.INPUTS`, `explain`, the partial-dependence keys and labels.
  Test: equal habits give equal shares across terms; cap at 1; raw field absent from every model.
- [ ] **2. Boosted model without driving data.** `preds["gbm_traditional"]`, lift
  `gbm_vs_gbm_traditional`; headline keys `gini_traditional_gbm`, `gini_lift_total`, and
  `gini_lift_from_telematics` = the like-for-like lift. Test: results carry all three and add up.
- [ ] **3. Exact parsing and pins.** `data.load` round-trips floats; `run_meta` lists
  scikit-learn, scipy and shap; `requirements-run.txt`; `make install-run`. Test: a value the
  default parser misreads loads exactly. Check: the curated model agrees on two pandas versions.
- [ ] **4. Pipeline test and CI.** `tests/test_pipeline.py` runs `pipeline.main(fast=True)` on the
  fixture into a temporary folder. CircleCI gains a browser-test job.
- [ ] **5. Run and write up.** `make all`, screenshots, README, data card, changelog, version 1.1.0.
- [ ] **6. Portfolio.** Update the page, cards, README, résumé if its figures move, and
  `telematics_numbers.py`; run that repo's gate; screenshots.
