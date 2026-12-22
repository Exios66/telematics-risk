import numpy as np

from telematics_risk import config as C
from telematics_risk import data
from telematics_risk import features as F


def test_column_lists_match_published_schema():
    assert len(C.RAW_TRADITIONAL) == 10
    assert len(C.TELEMATICS) == 39
    assert len(C.EXPECTED_COLUMNS) == 52
    assert C.CLAIM_AMOUNT not in C.TRADITIONAL + C.TELEMATICS


def test_annual_miles_and_policy_term(raw):
    out = F.add_derived(raw)
    np.testing.assert_allclose(out[F.ANNUAL_MILES], raw["Total.miles.driven"] / raw.exposure)
    assert set(out[F.TERM]) <= {"half_year", "partial_year", "annual"}
    assert (out.loc[raw.Duration == 182, F.TERM] == "half_year").all()
    assert (out.loc[raw.Duration >= 365, F.TERM] == "annual").all()
    assert out["Car.age"].min() >= 0


def test_capper_uses_train_quantiles_only(raw):
    fp = F.FeaturePipeline(q=0.9).fit(raw.iloc[:1000])
    test = fp.transform(raw.iloc[1000:])
    for col, hi in fp.capper.limits_.items():
        assert test[col].max() <= hi + 1e-9


def test_sparse_territory_pooled_into_base(raw):
    fp = F.FeaturePipeline(min_territory=100).fit(raw)
    out = fp.transform(raw)
    assert "11" not in set(out.Territory)
    assert fp.base_territory_ in set(out.Territory)


def test_claim_amount_never_a_frequency_feature():
    for tele in (False, True):
        assert C.CLAIM_AMOUNT not in F.gbm_features(C.TRADITIONAL, tele)
        assert C.CLAIM_COUNT not in F.gbm_features(C.TRADITIONAL, tele)
        assert C.DURATION not in F.gbm_features(C.TRADITIONAL, tele)


def test_split_is_stratified_and_disjoint(raw):
    parts = data.split(raw)
    ids = [set(p.policy_id) for p in parts.values()]
    assert sum(map(len, ids)) == len(raw)
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    rates = [(p.NB_Claim > 0).mean() for p in parts.values()]
    assert max(rates) - min(rates) < 0.01


def test_validate_rejects_amount_without_count(raw):
    import pytest

    bad = raw.copy()
    bad.loc[bad.index[0], ["NB_Claim", "AMT_Claim"]] = [0, 100.0]
    with pytest.raises(ValueError):
        data.validate(bad)


def test_days_share_does_not_depend_on_time_on_risk(raw):
    # two drivers on the road 3 days in 5, one insured for six months and one for a year; the raw
    # field (days / 365) reads 0.3 for the first and 0.6 for the second
    two = raw.iloc[:2].copy()
    two["Duration"] = [182, 365]
    two["Annual.pct.driven"] = [0.6 * 182 / 365, 0.6]
    np.testing.assert_allclose(F.add_derived(two)[F.DAYS_SHARE], 0.6)


def test_days_share_is_capped_at_every_insured_day(raw):
    # the synthetic file has drivers with more driving days than insured days
    one = raw.iloc[:1].copy()
    one["Duration"], one["Annual.pct.driven"] = 182, 0.578
    assert F.add_derived(one)[F.DAYS_SHARE].iloc[0] == 1.0


def test_no_model_uses_a_field_that_encodes_time_on_risk():
    from telematics_risk import glm_score
    from telematics_risk.models import glm as L

    used = (set(F.gbm_features(C.TRADITIONAL, True)) | set(F.CURATED_TELEMATICS)
            | set(L.TELEMATICS_TERMS) | {i.column for i in glm_score.INPUTS})
    assert not used & {"Annual.pct.driven", "Total.miles.driven"}
    assert F.DAYS_SHARE in used
    assert len(F.gbm_features(C.TRADITIONAL, True)) == len(C.TRADITIONAL) + len(C.TELEMATICS)
