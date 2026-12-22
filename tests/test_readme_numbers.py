"""The README's numbers are typed by hand; pin them to reports/results.json so a rerun that
moves them fails here instead of leaving the README stale."""

import json

import pytest

from telematics_risk import config as C

README = (C.ROOT / "README.md").read_text(encoding="utf-8")
R = json.loads((C.REPORTS / "results.json").read_text(encoding="utf-8"))


def _pc(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def _expected() -> list[str]:
    h, lift, fair, mon = R["headline"], R["gini_lift"], R["fairness"], R["monitoring"]
    gbm, glm = (R[k]["programs"]["surcharge_and_discount"] for k in ("tiers", "glm_tiers"))
    like, in_glm, total = (lift[k] for k in (
        "gbm_vs_gbm_traditional", "glm_telematics_vs_glm_traditional", "gbm_vs_glm_traditional"))
    lost, base, cred = (fair["gini_lost_dropping_both"], fair["variants"]["all_factors"],
                        R["tiers"]["credibility"])
    low = {m: next(r for r in rows if r["group"] == "Under 700")
           for m, rows in fair["ae_by_group"]["no_sex_no_credit"].items()}
    agree, perf = R["glm_tiers"]["agreement"], mon["performance"]
    ind = [t["indicated_factor"] for t in R["tiers"]["test"]]
    out = [
        f"**+{h['gini_lift_from_telematics']:.2f} Gini**",
        f"{h['gini_traditional_gbm']:.2f} (traditional factors) to {h['gini_chosen']:.2f}",
        f"95% interval +{like['lo']:.2f} to +{like['hi']:.2f}",
        f"+{in_glm['delta_gini']:.2f} to the GLM (+{in_glm['lo']:.2f} to +{in_glm['hi']:.2f})",
        f"{_pc(in_glm['delta_gini'] / total['delta_gini'])} of the +{total['delta_gini']:.2f}",
        f"add +{lift['glm_interactions_vs_glm_telematics']['delta_gini']:.3f} to the GLM",
        f"**{h['calibration_ae_test']:.2f} A/E**",
        f"**{_pc(glm['share_discounted'])} discounted**",
        f"×{glm['off_balance']:.2f} base-rate off-balance",
        "files " + ", ".join(f"×{f:.2f}" for f in glm["factors"].values()),
        f"plan discounts {_pc(gbm['share_discounted'])} and needs ×{gbm['off_balance']:.2f}",
        f"lose {_pc(-gbm['premium_change'])} of premium",
        f"needs ×{R['tiers']['programs']['discount_only']['off_balance']:.2f}",
        f"from ×{min(ind):.2f} to ×{max(ind):.2f}",
        f"k = {cred['k']:.0f} ",
        f"from {min(cred['z'].values()):.2f} for the tier",
        f"to {max(cred['z'].values()):.2f} for the one",
        f"agree for {_pc(agree['same_tier'])} of drivers and {_pc(agree['within_one'])}",
        f"Gini of {agree['gini_tiered_gbm']:.2f} and the GLM's {agree['gini_tiered_glm']:.2f}",
        f"factors, {agree['gini_filed_gbm']:.2f} and {agree['gini_filed_glm']:.2f}",
        f"{lost['traditional_glm']:.3f} Gini "
        f"({_pc(lost['traditional_glm'] / base['gini_traditional_glm'][0])}",
        f"{lost['gbm']:.3f} ({_pc(lost['gbm'] / base['gini_gbm'][0], 1)})",
        f"{lost['telematics_glm']:.3f} "
        f"({_pc(lost['telematics_glm'] / base['gini_telematics_glm'][0], 1)})",
        "{ae:.2f} times what it expects ({lo:.2f} to {hi:.2f})".format(**low["telematics_glm"]),
        f"against {low['gbm']['ae']:.2f} for the GBM",
        f"false alarm in {_pc(perf['false_alarm_fixed_band'], 1)}",
        f"cuts that to {_pc(perf['false_alarm_rule'], 1)}",
        f"Tier 1 expects {perf['power']['1']['expected_claims']:.0f} claims",
        f"caught {_pc(perf['power']['1']['2'])} of the time",
        f"under-predicts validation claims by ×{R['gbm']['ae_before_recalibration']['va']:.2f}",
    ]
    for m in R["frequency_metrics"].values():
        out.append(f"{m['gini']:.3f} [{m['gini_lo']:.2f}, {m['gini_hi']:.2f}]")
    return out


@pytest.mark.parametrize("snippet", _expected())
def test_readme_quotes_the_run(snippet):
    assert snippet in README
