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
