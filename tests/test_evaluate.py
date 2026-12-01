import numpy as np
import pytest

from telematics_risk import evaluate as E


def test_poisson_deviance_zero_for_perfect_fit():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert E.poisson_deviance(y, np.where(y > 0, y, 1e-12)) == pytest.approx(0.0, abs=1e-9)


def test_poisson_deviance_known_value():
    # unit deviance for y=0 is 2*mu; for y=1, mu=0.5 it is 2*(log 2 - 0.5)
    got = E.poisson_deviance(np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    assert got == pytest.approx((2 * 0.5 + 2 * (np.log(2) - 0.5)) / 2)


def test_gini_random_is_near_zero_and_oracle_is_high():
    rng = np.random.default_rng(0)
    n = 20_000
    w = np.ones(n)
    true_rate = rng.gamma(1.0, 0.05, n)
    y = rng.poisson(true_rate)
    assert abs(E.gini(y, rng.uniform(size=n), w)) < 0.05
    assert E.gini(y, true_rate, w) > 0.2
    assert E.normalized_gini(y, true_rate, w) <= 1.0


def test_gini_ranks_on_frequency_not_count():
    # Same frequency for everyone, different exposure: ranking on counts would show
    # spurious lift; ranking on frequency must not.
    w = np.array([0.5, 1.0] * 500)
    mu = 0.1 * w
    y = np.zeros_like(w)
    y[::7] = 1
    assert abs(E.gini(y, mu, w)) < 1e-9


def test_lorenz_curve_endpoints():
    x, c = E.lorenz_curve(np.array([0, 1, 0, 2.0]), np.array([0.1, 0.4, 0.2, 0.9]),
                          np.ones(4))
    assert (x[0], c[0], x[-1], c[-1]) == (0.0, 0.0, 1.0, 1.0)
    assert np.all(np.diff(x) >= 0) and np.all(np.diff(c) >= 0)


def test_lift_table_balances_and_has_equal_exposure_bins():
    rng = np.random.default_rng(1)
    w = rng.uniform(0.2, 1.0, 5000)
    mu = rng.gamma(1, 0.05, 5000) * w
    y = rng.poisson(mu).astype(float)
    t = E.lift_table(y, mu, w, k=10)
    assert len(t) == 10
    assert t.claims.sum() == y.sum()
    assert t.exposure.max() / t.exposure.min() < 1.05
    assert np.all(np.diff(t.expected_freq) > 0)


def test_double_lift_relativities_average_to_one():
    rng = np.random.default_rng(2)
    w = np.ones(4000)
    a = rng.gamma(1, 0.05, 4000)
    b = a * rng.uniform(0.5, 1.5, 4000)
    y = rng.poisson(a).astype(float)
    t = E.double_lift(y, a, b, w, k=5)
    assert np.average(t.actual_rel, weights=t.exposure) == pytest.approx(1.0)


def test_bootstrap_interval_contains_point():
    rng = np.random.default_rng(3)
    x = rng.normal(size=500)
    est, lo, hi = E.bootstrap(lambda v: float(np.mean(v)), (x,), n=200)
    assert lo <= est <= hi


def test_actual_to_expected():
    assert E.actual_to_expected(np.array([1, 0, 1]), np.array([0.5, 0.5, 1.0])) == 1.0
