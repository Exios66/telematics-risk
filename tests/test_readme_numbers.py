"""The README's headline numbers are typed by hand; pin them to reports/results.json so a
rerun that moves them fails here instead of leaving the README stale."""

import json

import pytest

from telematics_risk import config as C

README = (C.ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = json.loads((C.REPORTS / "results.json").read_text(encoding="utf-8"))
H = RESULTS["headline"]
PROG = RESULTS["tiers"]["programs"]["surcharge_and_discount"]


def _expected() -> list[str]:
    out = [
        f"+{H['gini_lift_from_telematics']:.2f} Gini",
        f"{H['gini_traditional']:.2f} (traditional GLM) to {H['gini_chosen']:.2f}",
        f"{H['calibration_ae_test']:.2f} A/E",
        f"{100 * H['share_earning_discount']:.0f}% discounted",
        f"×{PROG['off_balance']:.2f} base-rate off-balance",
    ]
    for m in RESULTS["frequency_metrics"].values():
        out.append(f"{m['gini']:.3f} [{m['gini_lo']:.2f}, {m['gini_hi']:.2f}]")
    return out


@pytest.mark.parametrize("snippet", _expected())
def test_readme_quotes_the_run(snippet):
    assert snippet in README
