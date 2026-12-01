import numpy as np
import pandas as pd
import pytest

from telematics_risk import fairness, tiers


def test_assign_edges():
    t = tiers.assign(np.array([0.1, 0.6, 0.84, 1.0, 1.15, 1.59, 5.0]), (0.6, 0.85, 1.15, 1.6))
    assert t.tolist() == [1, 2, 2, 3, 4, 4, 5]


def test_relativity_averages_to_one():
    rng = np.random.default_rng(0)
    trad = rng.gamma(2, 0.03, 1000)
    full = trad * rng.lognormal(0, 0.4, 1000)
    rel = tiers.telematics_relativity(full, trad)
    assert np.sum(rel * trad) / np.sum(trad) == pytest.approx(1.0)


def test_quintile_edges_give_equal_tiers():
    score = np.random.default_rng(3).lognormal(0, 1, 10_000)
    t = tiers.assign(score, tiers.fit_edges(score))
    assert np.allclose(np.bincount(t)[1:] / len(t), 0.2, atol=0.002)


def test_band_policy_caps_and_steps():
    pol = tiers.BandPolicy(floor=0.7, cap=1.25, step=0.05)
    np.testing.assert_allclose(pol.apply(np.array([0.41, 0.93, 1.02, 1.9])),
                               [0.70, 0.95, 1.00, 1.25])
    disc = tiers.BandPolicy(discount_only=True)
    assert disc.apply(np.array([1.6]))[0] == 1.0


def test_band_policy_never_breaks_an_off_step_bound():
    # 1.24 rounds to 1.25 and 0.71 to 0.70; both must stay inside [0.72, 1.23] on the step grid
    pol = tiers.BandPolicy(floor=0.72, cap=1.23, step=0.05)
    np.testing.assert_allclose(pol.apply(np.array([0.71, 1.0, 1.24])), [0.75, 1.0, 1.20])


def test_tier_table_indicated_factor_book_average_is_one():
    rng = np.random.default_rng(1)
    n = 5000
    trad = rng.gamma(2, 0.03, n)
    full = trad * rng.lognormal(0, 0.4, n)
    y = rng.poisson(full).astype(float)
    rel = tiers.telematics_relativity(full, trad)
    t = tiers.tier_table(tiers.assign(rel, tiers.fit_edges(rel)), y, trad, full, np.ones(n))
    assert np.average(t.indicated_factor, weights=t.trad_expected) == pytest.approx(1.0)
    assert t.share_drivers.sum() == pytest.approx(1.0)


def test_discount_only_program_needs_positive_off_balance():
    tier = np.array([1, 2, 3, 4, 5] * 100)
    eff = tiers.premium_effect(tier, {1: 0.7, 2: 0.9, 3: 1.0, 4: 1.0, 5: 1.0},
                               np.ones(500), np.ones(500))
    assert eff["off_balance"] > 1.0
    assert eff["share_discounted"] == pytest.approx(0.4)


def test_migration_and_ae_by_group():
    assert fairness.migration(np.array([1, 2, 3, 4]), np.array([1, 2, 4, 4])) == 0.25
    ae = fairness.ae_by_group(np.array([1, 0, 1, 1]), np.array([0.5, 0.5, 1, 1]),
                              pd.Series(["F", "F", "M", "M"]))
    assert ae["F"] == 1.0 and ae["M"] == 1.0


def _sample(seed, n=5000):
    rng = np.random.default_rng(seed)
    trad = rng.gamma(2, 0.03, n)
    model = trad * rng.lognormal(0, 0.5, n)
    y = rng.poisson(model).astype(float)
    return trad, model, y


def test_price_tiers_files_credibility_weighted_factors():
    s = {}
    for k, seed in (("va", 1), ("te", 2)):
        trad, model, y = _sample(seed)
        rel = tiers.telematics_relativity(model, trad)
        s[k] = tiers.Sample(tier=None, y=y, trad=trad, model=model, w=np.ones(len(y)),
                            losses=y * 1000.0), rel
    edges = tiers.fit_edges(s["va"][1])
    va = tiers.Sample(**{**s["va"][0].__dict__, "tier": tiers.assign(s["va"][1], edges)})
    te = tiers.Sample(**{**s["te"][0].__dict__, "tier": tiers.assign(s["te"][1], edges)})
    pols = {"surcharge_and_discount": tiers.BandPolicy(),
            "discount_only": tiers.BandPolicy(discount_only=True)}
    out = tiers.price_tiers(va, te, te.trad * 1000.0, pols)
    v = out["validation"]
    assert all(0 <= z <= 1 for z in out["credibility"]["z"].values())
    for name, pol in pols.items():
        prog = out["programs"][name]
        assert list(prog["factors"].values()) == pytest.approx(
            pol.apply(v.credible_factor.to_numpy()).tolist())
        assert list(prog["uncredible_factors"].values()) == pytest.approx(
            pol.apply(v.indicated_factor.to_numpy()).tolist())
        assert prog["off_balance"] > 0
    np.testing.assert_allclose(out["test"].credible_factor, v.credible_factor)
