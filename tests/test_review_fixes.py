import numpy as np
import pandas as pd
import pytest

from telematics_risk import evaluate as E
from telematics_risk.evaluate import garwood_interval
from telematics_risk.labels import feature_label
from telematics_risk.pipeline import _band_label


def test_feature_label_malformed_returns_raw():
    assert feature_label("Accel.miles") == "Accel.miles"
    assert feature_label("Brake.xmiles") == "Brake.xmiles"


def test_feature_label_valid_unchanged():
    assert feature_label("Brake.08miles") == "Harsh brakes per 1,000 mi"
    assert feature_label("Brake.09miles") == "Brakes ≥9 mph/s per 1,000 mi"
    assert feature_label("Accel.07miles") == "Accelerations ≥7 mph/s per 1,000 mi"


def test_lorenz_and_gini_raise_without_claims():
    y, mu, w = np.zeros(4), np.array([1.0, 2, 3, 4]), np.ones(4)
    with pytest.raises(ValueError, match="no claims"):
        E.lorenz_curve(y, mu, w)
    with pytest.raises(ValueError, match="no claims"):
        E.gini(y, mu, w)


def test_normalized_gini_raises_when_oracle_not_positive(monkeypatch):
    y, mu, w = np.array([1.0, 0, 0]), np.ones(3), np.ones(3)
    real = E.gini
    monkeypatch.setattr(E, "gini", lambda y, m, w: 0.0 if m is not mu else real(y, m, w))
    with pytest.raises(ValueError, match="oracle"):
        E.normalized_gini(y, mu, w)


def test_normalized_gini_normal_input():
    y, mu, w = np.array([0.0, 1, 0, 2]), np.array([0.1, 0.5, 0.2, 0.9]), np.ones(4)
    assert 0 < E.normalized_gini(y, mu, w) <= 1


def test_band_label_mileage_no_overlap():
    edges = [0, 2_000, 10_000, 12_500, 15_000, 20_000, np.inf]
    pairs = zip(edges, edges[1:], strict=False)
    labels = [_band_label(pd.Interval(a, b), "annual_miles") for a, b in pairs]
    assert labels == ["0-2k", "2-10k", "10-12.5k", "12.5-15k", "15-20k", "20k+"]
    assert _band_label(pd.Interval(5_000, 7_500), "annual_miles") == "5-7.5k"


def test_band_label_other_features_unchanged():
    assert _band_label(pd.Interval(2, 5), "harsh_brake") == "3-5"
    assert _band_label(pd.Interval(0.1, 0.2), "rush_hour_share") == "10-20%"


def test_garwood_interval_contains_point_estimate():
    k, e = np.array([0, 3, 50, 400]), np.array([10.0, 20.0, 100.0, 1000.0])
    lo, hi = garwood_interval(k, e)
    assert (lo >= 0).all() and lo[0] == 0
    assert (lo <= k / e).all() and (k / e <= hi).all()
