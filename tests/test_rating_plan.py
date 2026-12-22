"""The saved plan prices raw drivers exactly as the fitted model does, and refuses bad input."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import make_fixture

from telematics_risk import config as C
from telematics_risk import features as F
from telematics_risk import glm_score, monitor, score, tiers
from telematics_risk.models import glm as L
from telematics_risk.rating_plan import REQUIRED, FiledPlan, rating_tables


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    df = make_fixture(6000, seed=3)
    df["exposure"] = df["Duration"] / C.DAYS_PER_YEAR
    pipe = F.FeaturePipeline().fit(df)
    X = pipe.transform(df)
    y, w = X[C.CLAIM_COUNT].to_numpy(float), X["exposure"].to_numpy(float)
    glm = L.frequency_glm(C.TRADITIONAL, telematics=True).fit(X, y, w)
    trad = L.frequency_glm(C.TRADITIONAL, telematics=False).fit(X, y, w).predict(X, w)
    lr = glm_score.block_log_relativities(glm, X, glm_score.reference(X))
    s = glm_score.score(lr, glm_score.normalizer(lr, trad))
    edges = tiers.fit_edges(s)
    tier = tiers.assign(s, edges)
    programs = {k: {"factors": dict(zip(range(1, 6), f, strict=True)), "off_balance": 1.1}
                for k, f in (("surcharge_and_discount", (.7, .7, .75, 1.2, 1.25)),
                             ("discount_only", (.7, .7, .75, 1.0, 1.0)))}
    plan = FiledPlan.build(glm, X, pipe, X, s, edges, programs)
    mu = glm.predict(X, w)
    plan.spec["monitoring_baseline"] = monitor.baseline(X, tier, y, mu, w)
    path = plan.save(tmp_path_factory.mktemp("plan") / "plan.json")
    raw = df.drop(columns="exposure").reset_index(drop=True)
    raw["policy_id"] = np.arange(len(raw))
    return {"path": path, "plan": FiledPlan.load(path), "raw": raw, "score": s, "tier": tier,
            "mu": mu, "glm": glm, "X": X}


def test_saved_plan_matches_the_fitted_model_from_raw_columns(built):
    t = built["plan"].score(built["raw"]).table
    np.testing.assert_allclose(t.ubi_score, built["score"], rtol=1e-3)
    np.testing.assert_allclose(t.expected_claims, built["mu"], rtol=1e-3)
    assert (t.tier.to_numpy(int) != built["tier"]).mean() < 0.002
    assert (t.problem == "").all()


def test_a_model_with_interactions_is_refused(built):
    glm = L.GLM(built["glm"].terms, interactions=["a:b"])
    with pytest.raises(ValueError, match="interactions"):
        rating_tables(glm, built["X"])


def test_only_the_listed_columns_are_needed(built):
    a = built["plan"].score(built["raw"][REQUIRED].head(50)).table
    b = built["plan"].score(built["raw"].head(50)).table
    np.testing.assert_array_equal(a.ubi_score, b.ubi_score)


@pytest.mark.parametrize(("column", "value", "why"), [
    ("Duration", 0, "above 0 days"), ("Duration", 730, "over 366 days"),
    ("Total.miles.driven", np.nan, "missing or not a number"),
    ("Total.miles.driven", -5, "negative"), ("Pct.drive.wkend", 35, "between 0 and 1"),
    ("Avgdays.week", 8, "between 0 and 7"), ("Insured.sex", "X", "not one of Female, Male"),
    ("Region", None, "Region is missing"), ("Credit.score", "n/a", "not a number"),
    ("Car.age", -99, "Car.age is below -2"), ("Territory", np.inf, "Territory is not a code")])
def test_a_bad_row_gets_a_reason_and_no_price(built, column, value, why):
    d = built["raw"].head(3).copy()
    d[column] = d[column].astype(object)
    d.loc[1, column] = value
    t = built["plan"].score(d).table
    assert why in t.problem[1] and pd.isna(t.filed_factor[1]) and pd.isna(t.tier[1])
    assert (t.problem[[0, 2]] == "").all() and t.filed_factor[[0, 2]].notna().all()


def test_next_model_year_cars_are_priced(built):
    d = built["raw"].head(3).copy()
    d["Car.age"] = [-2, -1, 0]
    assert (built["plan"].score(d).table.problem == "").all()


def test_rows_with_repeated_index_labels_keep_their_own_price(built):
    d = built["raw"].head(4).copy()
    d.loc[2, "Duration"] = -1
    want = built["plan"].score(d).table
    d.index = [0, 1, 0, 1]
    got = built["plan"].score(d).table
    assert list(got.index) == [0, 1, 0, 1]
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want)


def test_an_infinite_base_premium_is_not_priced(built):
    d = built["raw"].head(2).assign(base_premium=[np.inf, 500.0])
    t = score.score_frame(built["plan"], d, "surcharge_and_discount")
    assert "base_premium" in t.problem[0] and pd.isna(t.premium[0]) and t.premium[1] > 0


def test_an_unseen_territory_rates_as_the_base_one(built):
    d, base = built["raw"].head(1), built["plan"].spec["base_territory"]
    two = pd.concat([d.assign(Territory=999), d.assign(Territory=int(base))], ignore_index=True)
    t = built["plan"].score(two).table
    assert t.expected_claims[0] == t.expected_claims[1]


def test_score_command(built, tmp_path, capsys):
    f, out = tmp_path / "d.csv", tmp_path / "s.csv"
    d = built["raw"].head(20).assign(base_premium=1000.0)
    d.to_csv(f, index=False)
    args = [str(f), "--plan", str(built["path"]), "--out", str(out)]
    assert score.main(args) == 0
    t = pd.read_csv(out)
    np.testing.assert_allclose(t.premium, (1100 * t.filed_factor).round(2))
    assert score.main([*args, "--program", "discount_only"]) == 0
    assert pd.read_csv(out).filed_factor.max() <= 1
    d.loc[3, "Duration"] = -1
    d.loc[4, "base_premium"] = np.nan
    d.to_csv(f, index=False)
    assert score.main(args) == 1
    assert "2 not priced" in capsys.readouterr().err
    assert pd.read_csv(out).premium.isna().sum() == 2


def test_score_command_refuses_unusable_files(built, tmp_path, capsys):
    f = tmp_path / "d.csv"
    built["raw"].head(5).drop(columns="Avgdays.week").to_csv(f, index=False)
    before = f.read_bytes()
    plan = ["--plan", str(built["path"])]
    assert score.main([str(f), *plan]) == 2
    assert "missing columns: Avgdays.week" in capsys.readouterr().err
    assert score.main([str(f), *plan, "--out", str(f)]) == 2 and f.read_bytes() == before
    assert score.main([str(tmp_path / "none.csv"), *plan]) == 2


def test_plan_file_is_strict_json_without_personal_rows(built):
    spec = json.loads(built["path"].read_text(), parse_constant=lambda c: pytest.fail(c))
    assert len(spec["model"]["factors"]) == len(C.TRADITIONAL) + len(L.TELEMATICS_TERMS)
