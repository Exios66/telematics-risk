"""The whole pipeline on generated data: every step runs, its outputs agree with each other, and
the page, memo and model card build from them. The numbers mean nothing; the wiring does."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import make_fixture

from telematics_risk import config as C
from telematics_risk import data, datacard, monitor, pipeline, plots, score, site


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """(results, reports folder) of a fast run on 8,000 generated policies."""
    reports = tmp_path_factory.mktemp("reports")
    df = make_fixture(8_000, seed=1)
    df["exposure"] = df["Duration"] / C.DAYS_PER_YEAR
    df["policy_id"] = np.arange(len(df))
    committed = C.FIGURES / "data" / "real_data_check.json"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(data, "load", lambda path=None: df.copy())
        mp.setattr(C, "REPORTS", reports)
        mp.setattr(C, "FIGURES", reports / "figures")
        mp.setattr(pipeline, "TABLES", reports / "tables")
        mp.setattr(pipeline, "CHART_DATA", reports / "figures" / "data")
        pipeline.main(fast=True, n_boot=10)
        datacard.main()
        # the fleet check needs its own download, so the page takes the committed one
        shutil.copy(committed, reports / "figures" / "data")
        site.build(out=reports / "index.html", reports=reports)
        yield json.loads((reports / "results.json").read_text()), reports


def test_headline_separates_driving_data_from_boosting(run):
    res, _ = run
    h, m, lift = res["headline"], res["frequency_metrics"], res["gini_lift"]
    assert h["gini_lift_from_telematics"] == pytest.approx(
        m["gbm"]["gini"] - m["gbm_traditional"]["gini"], abs=2e-4)
    assert h["gini_lift_total"] == pytest.approx(
        h["gini_lift_from_telematics"]
        + lift["gbm_traditional_vs_glm_traditional"]["delta_gini"], abs=3e-4)


def test_tiers_cover_the_test_set(run):
    res, reports = run
    for key, table in (("tiers", "tiers_test"), ("glm_tiers", "glm_tiers_test")):
        t = pd.read_csv(reports / "tables" / f"{table}.csv")
        assert t.policies.sum() == res["data"]["split_sizes"]["test"]
        assert set(res[key]["programs"]) == {"surcharge_and_discount", "discount_only"}


def test_every_fairness_variant_is_reported(run):
    res, _ = run
    assert set(res["fairness"]["variants"]) == {"all_factors", "no_sex", "no_credit",
                                                "no_sex_no_credit"}
    assert 0 <= res["fairness"]["proxy"]["sex_auc_from_telematics"] <= 1


def test_group_calibration_covers_every_test_driver(run):
    res, _ = run
    for variant in res["fairness"]["ae_by_group"].values():
        for rows in variant.values():
            sex = [r for r in rows if r["attribute"] == "Sex"]
            assert sum(r["drivers"] for r in sex) == res["data"]["split_sizes"]["test"]
            assert all(r["lo"] <= r["ae"] <= r["hi"] for r in rows)


def test_saved_plan_prices_and_monitors_a_raw_file(run, tmp_path):
    res, reports = run
    fp = res["filed_plan"]
    assert fp["not_priced"] == 0 and fp["max_relative_error_score"] < 0.005
    plan = ["--plan", str(reports / "filed_plan.json")]
    f = tmp_path / "period.csv"
    make_fixture(3000, seed=2).to_csv(f, index=False)
    assert score.main([str(f), *plan, "--out", str(tmp_path / "scored.csv")]) == 0
    assert monitor.main([str(f), *plan]) in (0, 1)


def test_calibration_chart_draws(run, monkeypatch):
    monkeypatch.setattr(plots, "DATA", run[1] / "figures" / "data")
    plots.style(plots.THEMES["light"])
    plots.plt.close(plots.chart9(plots.THEMES["light"]))


def test_page_memo_and_model_card_build_from_a_fresh_run(run):
    _, reports = run
    for name in ("index.html", "memo.md", "model_card.md"):
        text = (reports / name).read_text(encoding="utf-8")
        assert text and "[[" not in text.split("window.CASE_DATA")[0]


def test_run_records_every_library_that_sets_a_number(run):
    res, _ = run
    assert {"numpy", "pandas", "statsmodels", "lightgbm", "scikit-learn", "scipy",
            "shap"} <= set(res["meta"]["versions"])
