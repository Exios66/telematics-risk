import pytest

from telematics_risk import site


def test_fill_replaces_placeholders_and_rejects_unfilled():
    assert site.fill("a [[x]] b [[x_lo]]", {"x": 1, "x_lo": 2}) == "a 1 b 2"
    with pytest.raises(KeyError, match="unfilled placeholder"):
        site.fill("a [[x]] [[missing]]", {"x": 1})


def test_effective_text_groups_equal_factors():
    eff = {"1": 0.86, "2": 0.86, "3": 0.86, "4": 0.86, "5": 1.53}
    assert site._effective_text(eff) == (
        "Tier 1–4 drivers pay ×0.86 of today's rate and Tier 5 ×1.53")
    assert site._effective_text({"1": 1.0}) == "Tier 1 drivers pay ×1.00 of today's rate"


NEW_KEYS = ["cred_k", "cred_z_lo", "cred_z_hi", "cred_moved", "glm_same_tier", "glm_within_one",
            "gini_tiered_gbm", "gini_tiered_glm", "glm_off_balance", "glm_share_disc",
            "lost_glm", "lost_glm_pct", "ae_fem_glm_nosex", "ae_male_glm_nosex",
            "glm_migration", "model_card_url"]


def test_context_has_new_keys():
    ctx = site.context()
    for k in NEW_KEYS:
        assert k in ctx, k
        assert "nan" not in str(ctx[k]).lower(), k


def test_moved_text_names_changed_tiers():
    assert site._moved_text({"1": 0.7, "4": 0.9}, {"1": 0.7, "4": 0.8}) == "Tier 4 (×0.80 → ×0.90)"
    assert site._moved_text({"1": 0.7}, {"1": 0.7}) == "no tier"


@pytest.fixture(scope="module")
def model_card():
    return site.build_model_card(site.context()).read_text()


def test_model_card_builds_without_placeholders(model_card):
    assert "[[" not in model_card


def test_model_card_makes_no_compliance_claim(model_card):
    text = model_card.lower()
    assert "is compliant" not in text and "complies with" not in text


def test_model_card_labels_both_models(model_card):
    assert "filed model" in model_card and "benchmark" in model_card
    assert "proposed" in model_card.lower()  # monitoring thresholds are proposals


def test_run_meta_records_date_and_versions():
    from telematics_risk import pipeline
    m = pipeline.run_meta(n_boot=7)
    assert m["n_boot"] == 7 and len(m["run_date"]) == 10
    assert set(m["versions"]) == {"python", "numpy", "pandas", "statsmodels", "lightgbm"}


def test_model_card_states_run_date_and_versions(model_card):
    ctx = site.context()
    assert ctx["run_date"] in model_card and "lightgbm " in model_card


def test_tier_gini_is_also_reported_at_filed_factors():
    ctx = site.context()
    assert {"gini_filed_gbm", "gini_filed_glm"} <= set(ctx)
    page = site.fill((site.ASSETS / "page.html").read_text(), ctx)
    assert ctx["gini_filed_glm"] in page and "at the capped filed factors" in page


def test_page_makes_no_unsupported_complement_claim():
    page = (site.ASSETS / "page.html").read_text()
    assert "matters more than the formula" not in page


def test_glm_migration_is_called_structural(model_card):
    assert "structural" in model_card
    assert "structural" in (site.ASSETS / "page.html").read_text()


def test_page_is_published_from_docs_without_github_actions():
    """Pages serves main:/docs as-is (no Jekyll), so no GitHub Actions workflow is needed."""
    from telematics_risk import config as C
    assert site.OUT == C.ROOT / "docs" / "index.html"
    out = site.build()
    assert out == site.OUT and (out.parent / ".nojekyll").exists()
    assert not (C.ROOT / ".github" / "workflows").exists()
