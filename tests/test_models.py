"""Smoke tests: both model families fit the fixture, balance, and find the mileage signal."""

import numpy as np
import pytest

from telematics_risk import config as C
from telematics_risk import evaluate as E
from telematics_risk import features as F
from telematics_risk.models import gbm as G
from telematics_risk.models import glm as L


@pytest.fixture(scope="module")
def prepared(raw):
    fp = F.FeaturePipeline(min_territory=100).fit(raw)
    return fp.transform(raw)


def test_poisson_glm_balances_on_train(prepared):
    m = L.frequency_glm(C.TRADITIONAL, telematics=True).fit(
        prepared, prepared.NB_Claim, prepared.exposure)
    mu = m.predict(prepared, prepared.exposure.to_numpy())
    assert E.actual_to_expected(prepared.NB_Claim, mu) == pytest.approx(1.0, abs=1e-3)


def test_glm_mileage_relativity_increases(prepared):
    m = L.frequency_glm(C.TRADITIONAL, telematics=True).fit(
        prepared, prepared.NB_Claim, prepared.exposure)
    grid = np.log1p(np.array([2000.0, 20000.0]))
    rel = m.relativity_curve(prepared, "tm_log_annual_miles", grid).relativity
    assert rel.iloc[1] > rel.iloc[0]


def test_gbm_fits_calibrates_and_explains(prepared):
    m = G.PoissonGBM(F.gbm_features(C.TRADITIONAL, True),
                     params={"num_leaves": 7, "min_data_in_leaf": 50}, num_boost_round=60)
    m.fit(prepared, prepared.NB_Claim, prepared.exposure)
    before = m.predict(prepared.iloc[:200])
    cal = m.calibrate(prepared, prepared.NB_Claim, prepared.exposure)
    assert cal["slope"] > 0
    mu = m.predict(prepared, prepared.exposure)
    # Poisson MLE with an intercept balances exactly; a positive slope keeps the ranking
    assert E.actual_to_expected(prepared.NB_Claim, mu) == pytest.approx(1.0, abs=1e-6)
    after = m.predict(prepared.iloc[:200])
    assert (np.argsort(before, kind="stable") == np.argsort(after, kind="stable")).all()
    sv, base = m.shap_values(prepared.iloc[:50])
    # SHAP values plus base reproduce the log frequency
    np.testing.assert_allclose(
        np.exp(base + sv.sum(axis=1)), m.predict(prepared.iloc[:50]), rtol=1e-6)
    assert E.gini(prepared.NB_Claim, mu, prepared.exposure) > 0


def test_monotone_constraint_on_mileage(prepared):
    m = G.PoissonGBM(F.gbm_features(C.TRADITIONAL, True),
                     params={"num_leaves": 7, "min_data_in_leaf": 50}, num_boost_round=60)
    m.fit(prepared, prepared.NB_Claim, prepared.exposure)
    row = prepared.iloc[[0] * 20].copy()
    row[F.ANNUAL_MILES] = np.linspace(100, 40000, 20)
    assert np.all(np.diff(m.predict(row)) >= -1e-12)


def test_tuning_result_does_not_depend_on_the_number_of_workers(prepared, monkeypatch):
    monkeypatch.setattr(G, "GRID", {"num_leaves": [3, 7], "min_data_in_leaf": [50],
                                    "lambda_l2": [10.0]})
    got = []
    for workers in (1, 4):
        m = G.PoissonGBM(F.gbm_features(C.TRADITIONAL, True), num_boost_round=40)
        m.tune(prepared, prepared.NB_Claim, prepared.exposure, n_folds=3, workers=workers)
        got.append(m.cv_results_)
    assert got[0].equals(got[1])
