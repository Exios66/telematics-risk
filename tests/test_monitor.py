"""Alerts fire on real shifts, stay quiet on noise, and say when claims are too few to tell."""

import json

import numpy as np
import pandas as pd
import pytest
from test_rating_plan import built  # noqa: F401 (shared fixture)

from telematics_risk import config as C
from telematics_risk import fairness, monitor


def _status(r, check, cell):
    return r[(r.check == check) & (r.cell == cell)].status.item()


def _review(b, y, X=None, mu=None):
    X = b["X"] if X is None else X
    return monitor.review(b["plan"].spec["monitoring_baseline"], X, b["tier"], y,
                          b["mu"] if mu is None else mu, b["X"]["exposure"], n_boot=30)


def test_ae_status_needs_both_size_and_evidence():
    assert monitor.ae_status(1.08, 1.02, 1.14) == "no alert"  # real but immaterial
    assert monitor.ae_status(1.40, 0.70, 2.50) == "too few claims"
    assert monitor.ae_status(1.40, 1.10, 1.80) == "review"
    assert monitor.ae_status(0.70, 0.50, 0.95) == "review"


def test_every_cell_is_counted_once_per_attribute(built):  # noqa: F811
    rows = fairness.ae_table(np.ones(len(built["X"])), built["mu"],
                             monitor.cells(built["X"], built["tier"]))
    by = pd.DataFrame(rows).groupby("attribute")
    assert (by.drivers.sum() == len(built["X"])).all()
    np.testing.assert_allclose(by.expected.sum(), built["mu"].sum())
    r = rows[0]
    assert r["family_lo"] < r["lo"] < r["ae"] < r["hi"] < r["family_hi"]


def test_groups_put_boundary_values_in_the_right_band():
    d = pd.DataFrame({"Insured.sex": "Male", "Region": "Urban", "Insured.age": [16, 24, 25, 64, 65],
                      "Credit.score": [422, 699, 700, 849, 850]})
    g = fairness.groups(d)
    assert list(g["Age"]) == ["16-24", "16-24", "25-34", "55-64", "65+"]
    assert list(g["Credit score"]) == ["Under 700", "Under 700", "700-749", "800-849", "850+"]


def test_shifted_claims_in_one_tier_are_caught(built):  # noqa: F811
    mu = built["mu"] * 20  # enough claims to see a shift
    y = mu * np.where(built["tier"] == 5, 1.6, 1.0)
    r = _review(built, y, mu=mu)
    assert _status(r, "Actual-to-expected", "Tier 5") == "review"
    assert _status(r, "Actual-to-expected", "Tier 1") == "no alert"


def test_input_drift_is_caught_and_the_baseline_is_not(built):  # noqa: F811
    y = built["X"][C.CLAIM_COUNT]
    calm = _review(built, y)
    assert (calm[calm.check == "Input drift (PSI)"].status == "no alert").all()
    X = built["X"].assign(tm_annual_miles=built["X"].tm_annual_miles * 2)
    r = _review(built, y, X=X)
    d = r[r.check == "Input drift (PSI)"]
    assert (d.status == "review").sum() == 1 and "miles" in d[d.status == "review"].cell.item()


def test_psi_handles_ties_constants_and_tiny_samples():
    x = np.r_[np.zeros(900), np.linspace(1, 2, 100)]
    b = monitor.psi_bins(x)
    assert monitor.psi(b, x)[0] == pytest.approx(0) and all(s > 0 for s in b["share"])
    assert monitor.psi(monitor.psi_bins(np.ones(50)), np.ones(9))[0] == pytest.approx(0)
    rng = np.random.default_rng(0)
    v, noise = monitor.psi(monitor.psi_bins(rng.normal(size=5000)), rng.normal(size=20))
    assert noise > 0.25 and np.isfinite(v)  # 20 drivers cannot show drift at 0.25


def test_a_period_without_claims_does_not_crash(built):  # noqa: F811
    r = _review(built, np.zeros(len(built["X"])))
    assert _status(r, "Gini", "Whole book") == "too few claims"


def test_rule_performance_controls_false_alarms(built):  # noqa: F811
    p = monitor.rule_performance(built["X"], built["tier"], built["mu"], n=300)
    assert p["false_alarm_rule"] <= 0.08 < p["false_alarm_fixed_band"]
    for t in p["power"].values():
        assert t["1.25"] <= t["1.5"] <= t["2"]


def test_command_matches_drivers_between_periods(built, tmp_path, capsys):  # noqa: F811
    now, last = tmp_path / "now.csv", tmp_path / "last.csv"
    built["raw"].to_csv(now, index=False)
    moved = built["raw"].head(4000).copy()
    moved["Total.miles.driven"] = moved["Total.miles.driven"].sample(frac=1, random_state=0).values
    moved.to_csv(last, index=False)
    args = [str(now), "--plan", str(built["path"]), "--previous", str(last)]
    out = tmp_path / "r.csv"
    assert monitor.main([*args, "--out", str(out)]) == 1
    r = pd.read_csv(out)
    m = r[r.check == "Tier migration"].iloc[0]
    assert m.cell == "4,000 drivers in both periods" and m.status == "review"
    assert monitor.main([*args[:3], "--previous", str(now)]) in (0, 1)
    assert "0.000" in capsys.readouterr().out


def test_command_refuses_partial_files(built, tmp_path, capsys):  # noqa: F811
    f = tmp_path / "p.csv"
    d = built["raw"].head(50).copy()
    d.loc[7, "Avgdays.week"] = 9
    d.to_csv(f, index=False)
    plan = ["--plan", str(built["path"])]
    assert monitor.main([str(f), *plan]) == 2
    assert "row 9" in capsys.readouterr().err  # the line in the file, counting the header
    built["raw"].head(50).drop(columns=C.CLAIM_COUNT).to_csv(f, index=False)
    assert monitor.main([str(f), *plan]) == 2
    built["raw"].head(0).to_csv(f, index=False)
    assert monitor.main([str(f), *plan]) == 2


def test_a_ranking_drop_must_beat_the_noise_in_the_baseline_too(built):  # noqa: F811
    """The baseline Gini is an estimate: the same drop is evidence against a precise baseline
    and not against a vague one."""
    base = built["plan"].spec["monitoring_baseline"]
    assert 0 < base["gini_se"] < 0.2
    y = built["X"][C.CLAIM_COUNT].to_numpy(float)
    status = {}
    for se in (0.0, 5.0):
        r = monitor.review(base | {"gini": 0.95, "gini_se": se}, built["X"], built["tier"], y,
                           built["mu"], built["X"]["exposure"], n_boot=30)
        status[se] = _status(r, "Gini", "Whole book")
    assert status == {0.0: "review", 5.0: "too few claims"}


def test_a_period_with_one_claim_keeps_its_other_checks(built):  # noqa: F811
    """Some resamples then hold no claims, so the ranking has no interval."""
    y = np.zeros(len(built["X"]))
    y[0] = 1
    r = _review(built, y)
    assert _status(r, "Gini", "Whole book") == "too few claims"
    assert (r.check == "Input drift (PSI)").any()


@pytest.mark.parametrize("claims", [0.5, np.inf, -1, np.nan])
def test_command_refuses_claim_counts_that_are_not_counts(built, tmp_path, capsys, claims):  # noqa: F811
    d = built["raw"].copy()
    d[C.CLAIM_COUNT] = d[C.CLAIM_COUNT].astype(float)
    d.loc[0, C.CLAIM_COUNT] = claims
    d.to_csv(tmp_path / "d.csv", index=False)
    assert monitor.main([str(tmp_path / "d.csv"), "--plan", str(built["path"])]) == 2
    assert "whole number" in capsys.readouterr().err


def test_command_refuses_a_missing_policy_id(built, tmp_path, capsys):  # noqa: F811
    d = built["raw"].copy()
    d["policy_id"] = d["policy_id"].astype(float)
    d.loc[0, "policy_id"] = np.nan
    f = str(tmp_path / "d.csv")
    d.to_csv(f, index=False)
    assert monitor.main([f, "--previous", f, "--plan", str(built["path"])]) == 2
    assert "missing a policy_id" in capsys.readouterr().err


def test_command_refuses_a_plan_without_a_baseline(built, tmp_path, capsys):  # noqa: F811
    spec = {k: v for k, v in built["plan"].spec.items() if k != "monitoring_baseline"}
    (tmp_path / "plan.json").write_text(json.dumps(spec))
    built["raw"].to_csv(tmp_path / "d.csv", index=False)
    assert monitor.main([str(tmp_path / "d.csv"), "--plan", str(tmp_path / "plan.json")]) == 2
    assert "no monitoring baseline" in capsys.readouterr().err
