import math

import numpy as np
import pandas as pd
import pytest

from telematics_risk import credibility


def test_buhlmann_straub_known_answer():
    tier = np.array([1, 1, 1, 2, 2, 2])
    mu = np.ones(6)
    y = np.array([0, 1, 2, 2, 3, 4.0])
    bs = credibility.buhlmann_straub(tier, y, mu)
    assert bs.epv == pytest.approx(1.0)
    assert bs.vhm == pytest.approx(5 / 3)
    assert bs.k == pytest.approx(0.6)
    assert bs.z == pytest.approx({1: 3 / 3.6, 2: 3 / 3.6})


def test_no_between_tier_variance_gives_zero_credibility():
    tier = np.array([1, 1, 2, 2])
    mu = np.ones(4)
    y = np.array([0, 2, 0, 2.0])
    bs = credibility.buhlmann_straub(tier, y, mu)
    assert bs.vhm == 0 and math.isinf(bs.k) and bs.z == {1: 0.0, 2: 0.0}


def test_zero_claim_tier_is_finite():
    tier = np.array([1] * 50 + [2] * 50)
    mu = np.full(100, 0.05)
    y = np.r_[np.zeros(50), np.random.default_rng(0).poisson(0.3, 50)].astype(float)
    bs = credibility.buhlmann_straub(tier, y, mu)
    assert all(np.isfinite(v) and 0 <= v <= 1 for v in bs.z.values())


def test_limited_fluctuation():
    np.testing.assert_allclose(
        credibility.limited_fluctuation_z(np.array([0, 270.5, 1082, 5000])), [0, 0.5, 1, 1])


def test_add_credibility_endpoints():
    t = pd.DataFrame({"tier": [1, 2], "claims": [1082.0, 0.0],
                      "indicated_factor": [0.5, 2.0], "predicted_factor": [0.6, 1.5]})
    out = credibility.add_credibility(t, credibility.BuhlmannStraub(1, 1, 1, {1: 1.0, 2: 0.0}))
    assert out.credible_factor.tolist() == [0.5, 1.5]
    assert out.lf_factor.tolist() == [0.5, 1.0]
    assert "credible_factor" not in t  # returns a copy


def test_single_occupied_tier_gives_zero_vhm_not_nan():
    bs = credibility.buhlmann_straub(np.array([5, 5, 5, 5]), np.array([0, 1, 0, 1.0]), np.ones(4))
    assert bs.vhm == 0.0 and bs.k == math.inf and bs.z == {5: 0.0}
