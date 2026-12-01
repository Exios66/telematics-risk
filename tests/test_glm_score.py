"""The GLM telematics score, and the curves the rate-a-driver panel interpolates."""

import numpy as np
import pytest

from telematics_risk import config as C
from telematics_risk import features as F
from telematics_risk import glm_score, tiers
from telematics_risk.models import glm as L


@pytest.fixture(scope="module")
def fitted(raw):
    df = F.FeaturePipeline(min_territory=100).fit(raw).transform(raw)
    glm = L.frequency_glm(C.TRADITIONAL, telematics=True).fit(df, df.NB_Claim, df.exposure)
    return glm, df, glm_score.reference(df)


@pytest.fixture(scope="module")
def mu_trad(fitted):
    _, df, _ = fitted
    trad = L.frequency_glm(C.TRADITIONAL, telematics=False).fit(df, df.NB_Claim, df.exposure)
    return trad.predict(df, df.exposure.to_numpy())


def _values(df, r):
    return {i.display: float(df[i.display].iloc[r]) for i in glm_score.INPUTS}


def test_inputs_match_glm_telematics_terms():
    assert {i.column for i in glm_score.INPUTS} == set(L.TELEMATICS_TERMS)
    assert len(glm_score.INPUTS) == 11


def test_block_relativities_are_additive(fitted):
    glm, df, ref = fitted
    lr = glm_score.block_log_relativities(glm, df, ref)
    base = df.copy()
    for i in glm_score.INPUTS:
        base[i.display] = ref[i.display]
        base[i.column] = i.to_glm(ref[i.display])
    ones = np.ones(len(df))
    np.testing.assert_allclose(
        lr.sum(axis=1), np.log(glm.predict(df, ones)) - np.log(glm.predict(base, ones)),
        atol=1e-8)


def test_normalized_score_averages_to_one(fitted, mu_trad):
    lr = glm_score.block_log_relativities(*fitted)
    s = glm_score.score(lr, glm_score.normalizer(lr, mu_trad))
    assert np.sum(mu_trad * s) / np.sum(mu_trad) == pytest.approx(1.0)


def test_curve_interpolation_reproduces_score(fitted, mu_trad):
    glm, df, ref = fitted
    lr = glm_score.block_log_relativities(glm, df, ref)
    c = glm_score.normalizer(lr, mu_trad)
    exact = glm_score.score(lr, c)
    cv = glm_score.curves(glm, df, ref)
    inside = np.all([df[k["key"]].between(k["min"], k["max"]) for k in cv], axis=0)
    rows = np.flatnonzero(inside)  # drivers outside the slider ranges are clamped by design
    assert rows.size > 0.5 * len(df)
    approx = np.array([glm_score.interp_score(cv, _values(df, r), c) for r in rows])
    assert np.max(np.abs(approx / exact[rows] - 1)) < 0.005


def test_out_of_range_values_are_clamped(fitted, mu_trad):
    glm, df, ref = fitted
    cv = glm_score.curves(glm, df, ref)
    lo = {c["key"]: c["min"] - 1e6 for c in cv}
    at_min = {c["key"]: c["min"] for c in cv}
    assert glm_score.interp_score(cv, lo, 1.0) == pytest.approx(
        glm_score.interp_score(cv, at_min, 1.0))
    assert all(c["min"] < c["max"] for c in cv)


def test_curves_span_the_middle_98_percent_of_drivers(fitted):
    glm, df, ref = fitted
    for c, i in zip(glm_score.curves(glm, df, ref), glm_score.INPUTS, strict=True):
        g_lo, g_hi = (float(i.from_glm(b)) for b in glm.ranges_[i.column])
        q_lo, q_hi = df[i.display].quantile([0.01, 0.99])
        assert c["min"] == pytest.approx(max(q_lo, g_lo))
        assert c["max"] == pytest.approx(min(q_hi, g_hi))


def _presets(glm, df, ref, mu_trad):
    lr = glm_score.block_log_relativities(glm, df, ref)
    c = glm_score.normalizer(lr, mu_trad)
    s = glm_score.score(lr, c)
    tier = tiers.assign(s, tiers.fit_edges(s))
    cv = glm_score.curves(glm, df, ref)
    return glm_score.presets(glm, df, s, tier, ref, cv, c), cv, c


def test_presets_are_anonymous_and_carry_exact_scores(fitted, mu_trad):
    ps, cv, c = _presets(*fitted, mu_trad)
    assert len(ps) == 6 and [p["tier"] for p in ps] == [1, 2, 3, 4, 5, None]
    rng = {k["key"]: (k["min"], k["max"]) for k in cv}
    for p in ps:
        assert set(p) == {"name", "tier", "values", "score"}
        assert all(rng[k][0] <= v <= rng[k][1] for k, v in p["values"].items())
        assert glm_score.interp_score(cv, p["values"], c) == pytest.approx(p["score"], rel=0.005)


def test_tier_presets_are_real_drivers_inside_the_slider_ranges(fitted, mu_trad):
    glm, df, ref = fitted
    ps, _, _ = _presets(glm, df, ref, mu_trad)
    cols = [i.display for i in glm_score.INPUTS]
    for p in ps[:5]:
        hit = (df[cols] == [p["values"][k] for k in cols]).all(axis=1)
        assert hit.any(), p["name"]
