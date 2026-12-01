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
    approx = np.array([glm_score.interp_score(cv, _values(df, r), c) for r in range(len(df))])
    assert np.max(np.abs(approx / exact - 1)) < 0.005


def test_out_of_range_values_are_clamped(fitted, mu_trad):
    glm, df, ref = fitted
    cv = glm_score.curves(glm, df, ref)
    lo = {c["key"]: c["min"] - 1e6 for c in cv}
    at_min = {c["key"]: c["min"] for c in cv}
    assert glm_score.interp_score(cv, lo, 1.0) == pytest.approx(
        glm_score.interp_score(cv, at_min, 1.0))
    assert all(c["min"] < c["max"] and c["step"] > 0 for c in cv)


def test_presets_are_clamped_and_anonymous(fitted, mu_trad):
    glm, df, ref = fitted
    lr = glm_score.block_log_relativities(glm, df, ref)
    s = glm_score.score(lr, glm_score.normalizer(lr, mu_trad))
    tier = tiers.assign(s, tiers.fit_edges(s))
    cv = glm_score.curves(glm, df, ref)
    ps = glm_score.presets(df, s, tier, ref, cv)
    assert len(ps) == 6 and [p["tier"] for p in ps] == [1, 2, 3, 4, 5, None]
    rng = {c["key"]: (c["min"], c["max"]) for c in cv}
    for p in ps:
        assert set(p) == {"name", "tier", "values"}
        assert all(rng[k][0] <= v <= rng[k][1] for k, v in p["values"].items())
