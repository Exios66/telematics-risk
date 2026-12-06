# Portfolio polish and expansion (phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Status (2026-12-06): complete.** Shipped in PR #6 (merged 2026-12-01). Two deviations from the
> steps below, both recorded in the spec: the page moved from `site/index.html` to
> `docs/index.html`, and Pages deploys from `main:/docs` instead of a GitHub Actions workflow
> (Task 7 Step 3 is superseded). Topics, homepage and the social-preview upload need the
> owner (the session's proxy refuses repository-settings writes).

**Goal:** Add credibility-weighted tier factors, GLM-based filed-plan tiers with their own fairness results, a "rate a driver" panel, a generated model card, and the presentation layer (Pages, README, images) to `telematics-risk`.

**Architecture:** Two new focused modules (`credibility.py`, `glm_score.py`) hold the new math; `pipeline.py` wires them in and writes their results to `results.json` and the chart-data JSON; `site.py` templates every new number into the page, memo and a new model card; the panel is vanilla JS in `charts.js` reading `window.CASE_DATA.rate`. One full `make all` regenerates everything before the README's hand-copied numbers are written.

**Tech Stack:** Python 3.10+ (numpy, pandas, statsmodels, LightGBM), vanilla JS/CSS in a self-contained HTML page, pytest, ruff, Playwright (pre-installed; used only by skip-if-missing browser tests and the screenshot script), GitHub Actions for Pages only (superseded: Pages deploys from `main:/docs`).

**Spec:** `docs/superpowers/specs/2026-12-01-portfolio-polish-design.md`. Phase 2 (portfolio page in `Exios66/resume`) gets its own plan after this one is merged, because it follows that repo's own contract and quotes this run's final numbers.

## Global Constraints

- Python ≥ 3.10; CI runs 3.11 and 3.13. `python -m ruff check src tests` clean; `python -m pytest` green.
- Tests never download data; they use `tests/conftest.py`'s fixture or the committed `reports/`.
- Generated outputs (page, memo, model card) are fully templated from `reports/`; no hand-typed numbers. Hand-typed numbers live only in the README and are pinned by a test.
- `site/index.html` stays one self-contained file with no external requests.
- The panel shows the telematics **GLM**, says so, and labels the $1,000 premium as illustrative.
- The model card never states the model "is compliant" with anything.
- Credibility estimator is fixed before the full run and reported as is; never tuned to a result.
- Commits in this repo end with the trailers from the session's attribution reminder.
- Full `make all` runs once, after Tasks 1–5, before README numbers are written (Task 7).

## Review Focus

1. A tier with zero claims, or tiers whose actual-to-model ratios are identical (VHM ≤ 0), must give finite Z (0 when VHM ≤ 0), never NaN in JSON. → Task 1 tests.
2. A preset driver whose values sit outside the GLM's training range must be clamped to the slider range, and the panel must show finite numbers at every slider's min and max. → Task 2 test + Task 4 browser test.
3. At 390 px width the 11-slider panel must not cause horizontal page scroll. → Task 4 browser test.
4. A window resize re-renders charts; the panel must keep its slider values, preset and program. → Task 4 browser test.
5. The panel's score in the browser must equal the pipeline's GLM score for the preset drivers (JS and Python agree). → Task 4 browser test.

---

### Task 1: Credibility module

**Files:**
- Create: `src/telematics_risk/credibility.py`
- Test: `tests/test_credibility.py`

**Interfaces:**
- Produces:
  - `FULL_CREDIBILITY_CLAIMS: int = 1082`
  - `@dataclass(frozen=True) class BuhlmannStraub: epv: float; vhm: float; k: float; z: dict[int, float]` (k is `math.inf` when vhm ≤ 0)
  - `buhlmann_straub(tier: np.ndarray, y: np.ndarray, mu_model: np.ndarray) -> BuhlmannStraub` — driver-level nonparametric estimator on `X_ij = y_ij / mu_ij`, weights `m_ij = mu_ij` (spec §1 formulas verbatim); VHM floored at 0; `Z_i = m_i/(m_i+k)`, 0 when VHM ≤ 0.
  - `limited_fluctuation_z(claims: np.ndarray, standard: int = FULL_CREDIBILITY_CLAIMS) -> np.ndarray` = `min(1, sqrt(claims/standard))`.
  - `add_credibility(table: pd.DataFrame, bs: BuhlmannStraub) -> pd.DataFrame` — returns a copy of a `tiers.tier_table` frame with columns `Z_bs`, `credible_factor = Z_bs*indicated_factor + (1-Z_bs)*predicted_factor`, `Z_lf`, `lf_factor = Z_lf*indicated_factor + (1-Z_lf)*1.0`.

- [x] **Step 1: Write the failing tests**

```python
def test_buhlmann_straub_known_answer():
    tier = np.array([1, 1, 1, 2, 2, 2]); mu = np.ones(6); y = np.array([0, 1, 2, 2, 3, 4.])
    bs = credibility.buhlmann_straub(tier, y, mu)
    assert bs.epv == pytest.approx(1.0)
    assert bs.vhm == pytest.approx(5 / 3)
    assert bs.k == pytest.approx(0.6)
    assert bs.z == pytest.approx({1: 3 / 3.6, 2: 3 / 3.6})

def test_no_between_tier_variance_gives_zero_credibility():
    tier = np.array([1, 1, 2, 2]); mu = np.ones(4); y = np.array([0, 2, 0, 2.])
    bs = credibility.buhlmann_straub(tier, y, mu)
    assert bs.vhm == 0 and math.isinf(bs.k) and bs.z == {1: 0.0, 2: 0.0}

def test_zero_claim_tier_is_finite():
    tier = np.array([1] * 50 + [2] * 50); mu = np.full(100, 0.05)
    y = np.r_[np.zeros(50), np.random.default_rng(0).poisson(0.3, 50)].astype(float)
    bs = credibility.buhlmann_straub(tier, y, mu)
    assert all(np.isfinite(v) and 0 <= v <= 1 for v in bs.z.values())

def test_limited_fluctuation():
    np.testing.assert_allclose(credibility.limited_fluctuation_z(np.array([0, 270.5, 1082, 5000])),
                               [0, 0.5, 1, 1])

def test_add_credibility_endpoints():
    t = pd.DataFrame({"tier": [1, 2], "claims": [1082.0, 0.0],
                      "indicated_factor": [0.5, 2.0], "predicted_factor": [0.6, 1.5]})
    out = credibility.add_credibility(t, credibility.BuhlmannStraub(1, 1, 1, {1: 1.0, 2: 0.0}))
    assert out.credible_factor.tolist() == [0.5, 1.5]
    assert out.lf_factor.tolist() == [0.5, 1.0]
```

- [x] **Step 2: Run** `python -m pytest tests/test_credibility.py -q` — expected: FAIL (module missing).
- [x] **Step 3: Implement `credibility.py`** per the Interfaces block; module docstring states why the complement is the model's predicted factor and why X is actual/model (spec §1).
- [x] **Step 4: Run** `python -m pytest tests/test_credibility.py -q && python -m ruff check src tests` — expected: 5 passed, ruff clean.
- [x] **Step 5: Commit** `git add src/telematics_risk/credibility.py tests/test_credibility.py && git commit -m "Add Bühlmann-Straub and limited-fluctuation credibility for tier factors"` (+ trailers).

---

### Task 2: GLM telematics score and the panel's data

**Files:**
- Create: `src/telematics_risk/glm_score.py`
- Modify: `src/telematics_risk/labels.py` (labels for `Left.turn.intensity10`, `Right.turn.intensity10` if `feature_label` output is not short enough for a slider)
- Test: `tests/test_glm_score.py`

**Interfaces:**
- Consumes: `models.glm.GLM` (`terms`, `ranges_`, `predict`), `models.glm.TELEMATICS_TERMS`, `features.FeaturePipeline`.
- Produces:
  - `INPUTS: list[Input]` where `@dataclass(frozen=True) class Input: column: str` (GLM input column) `; display: str` (frame column shown on the slider) `; to_glm: Callable` (display → GLM input; `np.log1p` for miles, identity otherwise) `; from_glm: Callable` `; unit: str ; group: str`. Exactly the 11 keys of `TELEMATICS_TERMS`; miles is `column="tm_log_annual_miles", display="tm_annual_miles"`. Groups: "Mileage & usage" (miles, Annual.pct.driven, Avgdays.week), "Timing" (Pct.drive.wkend, tm_rush_share, tm_long_trip_share), "Behaviour" (the five event/turn rates).
  - `reference(df: pd.DataFrame) -> dict[str, float]` — median of each `display` column (call with validation).
  - `block_log_relativities(glm: GLM, df: pd.DataFrame, ref: dict) -> pd.DataFrame` — one column per `display` key: `log μ(ref row with this input = driver's) − log μ(ref row)`; the ref row is `df.iloc[[0]]` with all 11 inputs set to `ref`, so traditional factors cancel.
  - `normalizer(log_rel: pd.DataFrame, mu_trad: np.ndarray) -> float` = `Σ mu_trad·exp(Σ log_rel) / Σ mu_trad`.
  - `score(log_rel: pd.DataFrame, c: float) -> np.ndarray` = `exp(row sums) / c`.
  - `curves(glm: GLM, df: pd.DataFrame, ref: dict, n: int = 121) -> list[dict]` — per input: `key, label, unit, group, min, max, step, median, x, rel`. Range = `glm.ranges_[column]` mapped by `from_glm`. Grid uniform in `log1p(x)` for miles and the five rate features, uniform in x otherwise. `rel = exp(block relativity)` at each x. `step` = a round number giving ~100 slider positions.
  - `interp_score(curves: list[dict], values: dict[str, float], c: float) -> float` — Python mirror of the JS: clamp each value to `[min, max]`, `np.interp(value, x, rel)`, product, divide by `c`.
  - `presets(df_te: pd.DataFrame, score_te: np.ndarray, tier_te: np.ndarray, ref: dict, curves: list[dict]) -> list[dict]` — per tier 1–5, the test driver whose log score is nearest its tier's median log score: `{"name": "Tier N driver", "tier": N, "values": {key: clamped value}}`; then `{"name": "Book median", "tier": None, "values": ref}`. No policy ids.

- [x] **Step 1: Write the failing tests** (fixture: `FeaturePipeline().fit(raw)`, `frequency_glm(C.TRADITIONAL, telematics=True).fit(...)` on the transformed fixture, module-scoped)

```python
def test_inputs_match_glm_telematics_terms():
    assert {i.column for i in glm_score.INPUTS} == set(L.TELEMATICS_TERMS)

def test_block_relativities_are_additive(fitted):
    glm, df, ref = fitted
    lr = glm_score.block_log_relativities(glm, df, ref)
    base = df.copy()
    for i in glm_score.INPUTS: base[i.display] = ref[i.display]; base[i.column] = i.to_glm(ref[i.display])
    np.testing.assert_allclose(lr.sum(axis=1),
        np.log(glm.predict(df, np.ones(len(df)))) - np.log(glm.predict(base, np.ones(len(df)))), atol=1e-8)

def test_normalized_score_averages_to_one(fitted, mu_trad):
    lr = glm_score.block_log_relativities(*fitted)
    s = glm_score.score(lr, glm_score.normalizer(lr, mu_trad))
    assert np.sum(mu_trad * s) / np.sum(mu_trad) == pytest.approx(1.0)

def test_curve_interpolation_reproduces_score(fitted, mu_trad):
    glm, df, ref = fitted
    lr = glm_score.block_log_relativities(glm, df, ref); c = glm_score.normalizer(lr, mu_trad)
    exact = glm_score.score(lr, c); cv = glm_score.curves(glm, df, ref)
    approx = [glm_score.interp_score(cv, {i.display: df[i.display].iloc[r] for i in glm_score.INPUTS}, c)
              for r in range(len(df))]
    assert np.max(np.abs(np.array(approx) / exact - 1)) < 0.005

def test_presets_are_clamped_and_anonymous(fitted, mu_trad):
    ... # build presets; for every preset value: curve.min <= v <= curve.max; no key named "policy_id"; 6 presets
```

- [x] **Step 2: Run** `python -m pytest tests/test_glm_score.py -q` — expected: FAIL (module missing).
- [x] **Step 3: Implement `glm_score.py`** per the Interfaces block. Note `GLM._frame` reads `df[column]` for the GLM input (e.g. `tm_log_annual_miles`), so when setting a display value also set the GLM column via `to_glm`.
- [x] **Step 4: Run** `python -m pytest tests/test_glm_score.py -q && python -m ruff check src tests` — expected: all pass. If the 0.5% test fails, raise `n` or change spacing; do not loosen the threshold.
- [x] **Step 5: Commit** "Add the GLM telematics score and the rate-a-driver curves" (+ trailers).

---

### Task 3: Pipeline integration

**Files:**
- Modify: `src/telematics_risk/pipeline.py` (tiers block ~L331–358, fairness block ~L360–419, headline ~L421–430)
- Modify: `src/telematics_risk/config.py` (add `MONITORING`, used by Task 5)

**Interfaces:**
- Consumes: Task 1 (`buhlmann_straub`, `add_credibility`), Task 2 (all of `glm_score`).
- Produces (keys later tasks read; all rounded via `_round`):
  - `results.json` → `tiers.credibility = {"estimator": "buhlmann_straub_nonparametric", "complement": "model_predicted_factor", "epv", "vhm", "k", "z": {tier: Z}, "lf_standard_claims": 1082}`; `tiers.validation`/`tiers.test` records gain `Z_bs, credible_factor, Z_lf, lf_factor`; `tiers.programs.*.factors` now come from `BandPolicy.apply(credible_factor)` and also carry `"uncredible_factors"` (what the old rule, `apply(indicated_factor)`, would have filed) for the page to contrast.
  - `results.json` → `glm_tiers` with the same shape as `tiers` (edges, credibility, validation, test, programs) for the GLM score, plus `agreement = {"same_tier", "within_one", "gini_tiered_gbm", "gini_tiered_glm"}` where `gini_tiered_* = E.gini(y_te, mu_trad_te * credible_factor[tier_te], w_te)` for each scheme.
  - `results.json` → `fairness` gains, per variant: `variants[v].gini_telematics_glm` (bootstrap tuple), `ae_by_sex[v].telematics_glm`, `tier_mix_by_sex_glm[v]`, `migration_vs_all_factors[v].glm_tier`, `gini_lost_dropping_both.telematics_glm`. The telematics GLM is refit per variant with `L.frequency_glm(trad, telematics=True)`; its tiers use its own score, normalizer and validation edges.
  - `reports/figures/data/chart6_tiers_fairness.json` unchanged shape plus `credibility` and the new record columns.
  - `reports/figures/data/rate_a_driver.json` = `{"model": labels["glm_telematics"], "normalizer", "features": curves, "edges", "tiers": [{tier, indicated, predicted, z, credible}], "programs": {name: {"factors", "off_balance"}}, "presets", "agreement", "base_premium": 1000}`.
  - `reports/tables/glm_tiers_validation.csv`, `glm_tiers_test.csv`.
  - `config.MONITORING = {"ae_band": (0.90, 1.10), "gini_drop_alert": 0.05, "tier_migration_alert": 0.10, "psi_alert": 0.25, "cadence": "quarterly"}` (proposed thresholds, spec §3).

- [x] **Step 1: Refactor the tier block into `_tier_program(tier_va, tier_te, mu_trad, mu_model, sev_pred, ...) -> dict`** so GBM and GLM schemes share one code path (indications, credibility, both `BandPolicy` programs, premium effects, tables). GBM behaviour other than the credibility change must be identical.
- [x] **Step 2: Add the GLM scheme** (score on va/te via `glm_score`, `fit_edges` on validation, `_tier_program`, agreement) and the `rate_a_driver.json` dump.
- [x] **Step 3: Extend the fairness loop** with the telematics-GLM variants per the Produces block.
- [x] **Step 4: Run** `make data facts report-fast` (≈3 min; the CSV downloads with checksum check). Expected: exit 0; then
  `python -c "import json;r=json.load(open('reports/results.json'));print(r['tiers']['credibility'],r['glm_tiers']['agreement'],r['fairness']['gini_lost_dropping_both'])"` prints finite numbers, every Z in [0,1].
- [x] **Step 5: Run** `python -m pytest -q && python -m ruff check src tests` — expected green.
- [x] **Step 6: Commit** "Credibility-weight the tier factors, add GLM filed-plan tiers and their fairness results" (+ trailers), staging source files only. Leave the fast-run outputs in `reports/`/`site/` unstaged in the working tree: Tasks 4–5 build and test against them, and Task 6's full run replaces them before anything under `reports/` is committed. (Whether non-tier results reproduce exactly is checked against the committed full run in Task 6.)

---

### Task 4: Page: credibility in chart 6, the rate-a-driver panel, section 5 text, memo

**Files:**
- Modify: `src/telematics_risk/site.py` (context keys, payload `"rate": _load("rate_a_driver")`)
- Modify: `src/telematics_risk/site_assets/charts.js` (chart6 series; new `rate(host)` registered in `charts`)
- Modify: `src/telematics_risk/site_assets/style.css` (panel styles; both themes)
- Modify: `src/telematics_risk/site_assets/page.html` (section 5; section 8 bullet "Credibility-weight the tier factors" → retention only; footer link to model card)
- Modify: `src/telematics_risk/site_assets/memo.md` (credibility sentence; filed-GLM tiers sentence)
- Test: `tests/test_site.py`, `tests/browser/test_page.py`

**Interfaces:**
- Consumes: Task 3's JSON keys.
- Produces: context keys used by page/memo/card (Task 5 reuses them): `cred_k`, `cred_z_lo`, `cred_z_hi`, `cred_moved` (text naming tiers whose filed factor changed vs `uncredible_factors`, or "no tier's filed factor"), `glm_same_tier`, `glm_within_one`, `gini_tiered_gbm`, `gini_tiered_glm`, `glm_off_balance`, `glm_share_disc`, `lost_glm`, `lost_glm_pct`, `ae_fem_glm_nosex`, `ae_male_glm_nosex`, `glm_migration`, `model_card_url` (`REPO_URL + "/blob/main/reports/model_card.md"`).

- [x] **Step 1: Write failing tests.** In `tests/test_site.py`: `test_context_has_new_keys` (after Task 3's fast run the committed-or-regenerated `reports/` has them; assert each key above in `site.context()` and its value contains no "nan"). In `tests/browser/test_page.py` (`pytest.importorskip("playwright")`; skip if Chromium fails to launch; build the page with `site.build()` first):
  - `test_panel_matches_pipeline_for_presets`: for each preset button, the panel's displayed score (read from `[data-rate-score]`'s `data-value` attribute, unrounded) equals `glm_score.interp_score(...)` on the same preset values within 1e-9 relative.
  - `test_panel_extremes_are_finite`: set every slider to min, then max (dispatch `input`); every output text matches `/^[×$−\-\d.,% ]+|Tier \d$/` and contains no "NaN"/"Infinity".
  - `test_no_horizontal_scroll_at_390`: viewport 390×844: `document.documentElement.scrollWidth <= 390`.
  - `test_resize_keeps_panel_state`: pick "Tier 4 driver", program "Discount only", move one slider; resize 1280→700 px; the slider value, `aria-pressed` preset/program and score are unchanged.
  - `test_no_console_errors_light_and_dark`: load in both color schemes; zero console errors.
- [x] **Step 2: Run** `python -m pytest tests/test_site.py tests/browser -q` — expected: FAIL.
- [x] **Step 3: Implement.** Panel layout and copy per spec §2 (title "Rate a driver with the filed model"; one-at-a-time note; "$1,000 traditional premium (illustrative)"); native `<input type="range">` with `<label>` and `<output>`; state kept in `host.dataset` like chart6 (`prog`, `preset`, `vals` as JSON); score = product of linearly interpolated curve values ÷ `normalizer`; tier via edges (`searchsorted` right, as `tiers.assign`); show indicated, credibility-weighted, filed (program), after off-balance, premium and change. Chart 6: third series "Credibility-weighted" as a marker. Section 5 text: one paragraph on credibility (`cred_*` keys, `cred_moved`), one on filing the GLM (`glm_*` keys, agreement), placed before the panel.
- [x] **Step 4: Run** `python -m telematics_risk.site && python -m pytest -q && python -m ruff check src tests` — expected: all pass.
- [x] **Step 5: Screenshot check:** open `site/index.html` at 1280 and 390 px, light and dark; look at section 5 and the panel (scale 1, not committed).
- [x] **Step 6: Commit** "Add the rate-a-driver panel and credibility to the case study" (+ trailers), source files only (not `site/` or `reports/memo.md` yet).

---

### Task 5: Model card

**Files:**
- Create: `src/telematics_risk/site_assets/model_card.md`
- Modify: `src/telematics_risk/site.py` (`build_model_card(ctx) -> Path`, called from `build()`; context keys for monitoring constants `mon_ae_lo`, `mon_ae_hi`, `mon_gini_drop`, `mon_migration`, `mon_psi`, `mon_cadence`, plus run date and seed)
- Modify: `src/telematics_risk/site_assets/memo.md` (link to model card), `Makefile` (`site` help text mentions the card)
- Test: `tests/test_site.py`

**Interfaces:**
- Consumes: Task 4's context keys; `config.MONITORING`.
- Produces: `reports/model_card.md`.

- [x] **Step 1: Write failing tests:** `test_model_card_builds_without_placeholders` (`site.build_model_card(site.context())` returns a path whose text has no `[[`); `test_model_card_makes_no_compliance_claim` (lowercased text contains neither "is compliant" nor "complies with"); `test_model_card_labels_both_models` (text contains "filed model" and "benchmark").
- [x] **Step 2: Run** — expected FAIL.
- [x] **Step 3: Write the template** with the sections in spec §3, labelling each number's model, monitoring thresholds marked "proposed".
- [x] **Step 4: Run** `python -m pytest tests/test_site.py -q && python -m ruff check src tests` — expected pass.
- [x] **Step 5: Commit** "Add a generated model card" (+ trailers).

---

### Task 6: Full regeneration

**Files:** regenerated `reports/**`, `site/index.html`.

- [x] **Step 1: Run** `make all` in the background (≈20 min on 4 cores; `no_output` stretches of several minutes are normal). Expected: exit 0.
- [x] **Step 2: Check reproducibility of what should not move:** `git diff reports/tables/frequency_metrics.csv reports/tables/shap_importance.csv reports/tables/real_data_check.csv` — expected: no diff. Any diff stops the task for diagnosis.
- [x] **Step 3: Read the new tier results** (`tiers.credibility`, `programs`, `glm_tiers`, fairness GLM keys) and write them down for Task 7 and the final report, including whether filed factors moved.
- [x] **Step 4: Run** `python -m pytest -q` (browser tests included here) — expected pass.
- [x] **Step 5: Commit** "Regenerate all outputs with credibility and GLM tiers" (+ trailers).

---

### Task 7: Presentation layer

**Files:**
- Create: `.github/workflows/pages.yml`, `scripts/screenshots.py`, `tests/test_readme_numbers.py`
- Create (generated): `reports/figures/hero.png`, `reports/figures/social-preview.png`
- Modify: `README.md`, `Makefile` (`screenshots` target, not part of `all`)

**Interfaces:**
- Consumes: final `reports/results.json`, `site/index.html`.
- Produces: Pages URL `https://exios66.github.io/telematics-risk/`.

- [x] **Step 1: Write the failing README test** `tests/test_readme_numbers.py`: load `results.json`; build expected strings and assert each is in `README.md`: `f"+{headline.gini_lift_from_telematics:.2f} Gini"`, `f"{gini_traditional:.2f} (traditional GLM) to {gini_chosen:.2f}"`, `f"{calibration_ae_test:.2f} A/E"`, `f"{share_earning_discount*100:.0f}% discounted"`, `f"×{off_balance:.2f} base-rate off-balance"`, and each frequency-metrics row's `f"{gini:.3f} [{gini_lo:.2f}, {gini_hi:.2f}]"`.
- [x] **Step 2: Run** it — expected FAIL wherever Task 6 moved a number (and on phrasing changes).
- [x] ~~**Step 3: Pages workflow** `pages.yml`: on push to `main` with `paths: [site/**, .github/workflows/pages.yml]` and `workflow_dispatch`; `permissions: {contents: read, pages: write, id-token: write}`; `concurrency: {group: pages, cancel-in-progress: false}`; steps `actions/checkout@v4`, `actions/configure-pages@v5`, `actions/upload-pages-artifact@v3` (`path: site`), `actions/deploy-pages@v4`. Comment at top: deploy only, CI stays on CircleCI.~~ Superseded: no workflow; Pages deploys from `main:/docs`.
- [x] **Step 4: Screenshot script** `scripts/screenshots.py` (Playwright, file:// URL): `hero.png` = page top through the results strip, 1280 wide, light, deviceScaleFactor 2; `social-preview.png` = 1280×640 at scale 1, light, page top. `make screenshots` runs it. Run it; look at both images.
- [x] **Step 5: README rework** per spec §4: title, one-line pitch, badges (CircleCI `https://circleci.com/gh/Exios66/telematics-risk.svg?style=shield`, Python ≥3.10, MIT, "Live case study" → Pages URL), hero image linked to Pages, "In 30 seconds" (3 bullets), skills line; existing content below with Task 6's numbers, the credibility and filed-GLM findings, model card link; "Decisions" table gains a credibility row; Limits drops "not credibility-weighted"; "How to run" mentions `make screenshots`. Case-study link → Pages URL, with "or open `site/index.html` locally".
- [x] **Step 6: Run** `python -m pytest -q && python -m ruff check src tests` — expected pass.
- [x] **Step 7: Repo metadata:** try `gh api -X PUT repos/Exios66/telematics-risk/topics -f "names[]=insurance" ...` (topics from spec §4) and `gh api -X PATCH repos/Exios66/telematics-risk -f homepage=https://exios66.github.io/telematics-risk/`. If the proxy refuses, record the exact steps for the user instead.
- [x] **Step 8: Commit** "Host the case study on Pages and rework the README for the portfolio" (+ trailers) and push to `claude/bold-bell-rqz9wa`.

---

### Task 8: Final check and hand-off

- [x] **Step 1:** `python -m pytest -q`, `python -m ruff check src tests`, CircleCI status for the pushed head (`curl` the CircleCI API; proxy-authenticated) — expected green.
- [x] **Step 2:** Whole-branch review (superpowers:requesting-code-review).
- [x] **Step 3:** Report to the user: what changed, the new numbers (and whether credibility moved the filed plan), the manual steps (Pages source = deploy from `main` / `/docs`, as amended; upload `reports/figures/social-preview.png`; topics/homepage if not set), and ask whether to open a PR. Then write the phase-2 plan.
