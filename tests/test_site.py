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
