# Changelog

Notable changes to the analysis, the generated reports and the case-study page. Dates are merge dates on `main`.

## 1.1.0 (2026-12-22)

**Corrected figures.** These replace numbers published in 1.0.

* **The headline gain from driving data is +0.40 Gini, not +0.46.** The old figure compared a boosted model with driving data to a GLM without it, so it also counted the gain from boosting. A LightGBM fitted on the traditional factors alone (Gini 0.34) now separates the two. +0.46 is still reported, as the total.
* **Share of insured days driven was mislabelled.** The source field is a share of the year, so a driver insured for six months could not exceed about 0.5. It is now divided by the days insured, in every model, chart and label. The filed GLM's factors move from ×0.70, ×0.70, ×0.70, ×1.15, ×1.25 to ×0.70, ×0.70, ×0.75, ×1.20, ×1.25.
* **Runs repeat across library versions.** pandas before 3.1 rounds some decimals when it reads the CSV, which changed the boosted model. The loader now reads them exactly, `requirements-run.txt` pins the versions behind the committed reports, and `make install-run` installs them.
* **"Driving behaviour can replace credit" is withdrawn.** It holds for ranking drivers. Without credit, claims from drivers scoring under 700 run at 1.54 times what the filed model expects.

**New**

* **Scoring.** The filed plan is saved as rating tables in `reports/filed_plan.json`, and `python -m telematics_risk.score` prices a CSV of drivers from it.
* **Monitoring.** `python -m telematics_risk.monitor` checks a period for calibration by tier and group, ranking, input drift and tier changes, allowing for claim volume. The case study has a section on its false alarms and what it can miss.
* **Intervals by group.** Actual-to-expected claims by sex, age, region and credit score, with exact Poisson intervals, for every model with and without sex and credit.
* Tests run the whole pipeline on a generated fixture, CircleCI has a job that fails if the browser tests skip, and the README's figures are checked against the run.

## 1.0.1 (2026-12-07)

* **Readable charts and screenshots.** Secondary text (axis titles, ticks, legends, subtitles, captions) is near-black on the page and in every chart, at least 7:1 against its background in both themes; a test enforces it.
* Chart titles, subtitles and axis labels cut to one clear line each. The Lorenz chart is keyed once instead of labelled twice, crowded tick labels are fixed, and percentages drop needless decimals.
* The README's rate-a-driver image shows the controls and the result without the long method note, which stays on the page.

## 1.0.0 (2026-12-07)

* **Rating exhibit** on the case study: indicated, credibility-weighted and filed factor per tier, what each tier pays after the off-balance, and the loss-ratio spread before and after, all generated from the run.
* **Glossary** of the 14 pricing and modelling terms the page uses, and a **Reproduce it** appendix with the commands and run metadata.
* The page's embedded chart data is rounded to what the charts can draw: the page is about half the size (471 KB, 154 KB gzipped, from 883 KB and 330 KB) and a test bounds the rounding error.
* The memo's author and the model card's case-study link come from the same constants as the page.
* The exhibit's eight columns fit the text column on wide screens; on phones the tier column stays put while the figures scroll, with a hint shown only when the table overflows. Wide tables scroll from the keyboard.
* The README hero image no longer slices the top bar.
* A reading guide at the top of the README, `make check` (lint, then tests), `CITATION.cff` and this changelog.

## 0.3.0 (2026-12-06)

* Case-study page redesign: sticky section nav with the current section marked, a hero with four headline numbers, a social-preview card, print styles, and link colours that meet WCAG AA in both themes.
* The saved light or dark theme is applied before first paint.
* README reorganized around the results and key decisions, with a repository layout map; `make help` lists every target.

## 0.2.0 (2026-12-01)

* Bühlmann-Straub credibility for the tier factors, and a filed plan tiered on the explainable telematics GLM next to the GBM benchmark.
* The rate-a-driver panel, the generated model card, and hosting on GitHub Pages from `main:/docs`.

## 0.1.0 (2026-11-30)

* Poisson and Gamma GLMs, LightGBM with monotone constraints and recalibration, bootstrap Gini, SHAP, fairness refits, the real-data check on the Irish fleet set, the memo and the case-study page.
* CircleCI on Python 3.10, 3.11 and 3.13; deterministic LightGBM across thread counts.
