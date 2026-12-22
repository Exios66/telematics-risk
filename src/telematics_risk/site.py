"""Build the standalone case-study page: ``docs/index.html``.

GitHub Pages serves ``main:/docs`` as-is (``docs/.nojekyll`` turns off Jekyll), so publishing
needs no GitHub Actions workflow.

One self-contained file (CSS, JS and chart data inlined; no external requests), so it can be
opened locally, hosted anywhere, or ported into the portfolio site. Every number in the text
is formatted from ``reports/results.json``, ``reports/data_facts.json`` and the chart data,
so re-running the pipeline updates the page.

Also writes ``reports/memo.md`` and ``reports/model_card.md`` from their templates in
``site_assets`` with the same numbers.

Usage: ``python -m telematics_risk.site``
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
from pathlib import Path

from . import config as C
from .labels import LABELS, feature_label

ASSETS = Path(__file__).parent / "site_assets"
OUT = C.ROOT / "docs" / "index.html"
REPO_URL = "https://github.com/Exios66/telematics-risk"
MODEL_CARD_URL = REPO_URL + "/blob/main/reports/model_card.md"
PAGES_URL = "https://exios66.github.io/telematics-risk/"
PORTFOLIO_URL = "https://exios66.github.io/resume/"
SOCIAL_IMAGE_URL = ("https://raw.githubusercontent.com/Exios66/telematics-risk/main/"
                    "reports/figures/social-preview.png")
AUTHOR = "Jack J. Burleson"


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load(name: str) -> dict:
    return _read_json(C.FIGURES / "data" / f"{name}.json")


def _long_date(iso: str) -> str:
    """'2026-12-01' -> '1 December 2026'."""
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def f2(v, d=2) -> str:
    return f"{v:.{d}f}"


def pc(v, d=0) -> str:
    return f"{100 * v:.{d}f}%"


def context() -> dict:
    r = _read_json(C.REPORTS / "results.json")
    facts = _read_json(C.REPORTS / "data_facts.json")
    real = _load("real_data_check")
    fm, lift, tiers, fair = r["frequency_metrics"], r["gini_lift"], r["tiers"], r["fairness"]
    prog = tiers["programs"]["surcharge_and_discount"]
    disc = tiers["programs"]["discount_only"]
    eff = prog.get("effective_factors") or {
        k: v * prog["off_balance"] for k, v in prog["factors"].items()}
    ind = [t["indicated_factor"] for t in tiers["test"]]
    term = {t["policy_term"]: t["freq"] for t in facts["frequency_by_term"]}
    feats = {x["feature"]: x for x in real["features"]}
    comp = real["synthetic_comparators"]
    shap_feats = [f["feature"] for f in _load("chart5_shap")["features"][:6]]
    if shap_feats[0] != "tm_annual_miles":  # the memo and page text say "Mileage dominates"
        raise ValueError(f"top SHAP feature is {shap_feats[0]!r}, not mileage: "
                         "update the narrative in site_assets before building")
    shap_top = [feature_label(f) for f in shap_feats]
    cred, glm = tiers["credibility"], r["glm_tiers"]
    glm_prog = glm["programs"]["surcharge_and_discount"]
    agree = glm["agreement"]
    z = list(cred["z"].values())
    glm_nosex = fair["ae_by_sex"]["no_sex_no_credit"]["telematics_glm"]
    cal = r["gbm"]["recalibration"]
    dec = _load("chart4_calibration")["deciles"]["gbm"]  # riskiest decile last
    top2, rest = dec[-2:], dec[:-2]
    n_claims = sum(d["claims"] for d in dec)

    return {
        "g_trad": f2(fm["glm_traditional"]["gini"]), "g_tel": f2(fm["glm_telematics"]["gini"]),
        "g_int": f2(fm["glm_interactions"]["gini"]), "g_cur": f2(fm["gbm_curated"]["gini"]),
        "g_gbm": f2(fm["gbm"]["gini"]),
        "g_gbm_lo": f2(fm["gbm"]["gini_lo"]), "g_gbm_hi": f2(fm["gbm"]["gini_hi"]),
        "lift_tel": f2(lift["glm_telematics_vs_glm_traditional"]["delta_gini"]),
        "lift_tel_lo": f2(lift["glm_telematics_vs_glm_traditional"]["lo"]),
        "lift_tel_hi": f2(lift["glm_telematics_vs_glm_traditional"]["hi"]),
        # like for like: the same boosted model with and without driving data
        "g_gbm_trad": f2(fm["gbm_traditional"]["gini"]),
        "lift_tm": f2(lift["gbm_vs_gbm_traditional"]["delta_gini"]),
        "lift_tm_lo": f2(lift["gbm_vs_gbm_traditional"]["lo"]),
        "lift_tm_hi": f2(lift["gbm_vs_gbm_traditional"]["hi"]),
        "lift_boost": f2(lift["gbm_traditional_vs_glm_traditional"]["delta_gini"]),
        # telematics and boosting together
        "lift_gbm": f2(lift["gbm_vs_glm_traditional"]["delta_gini"]),
        "lift_gbm_lo": f2(lift["gbm_vs_glm_traditional"]["lo"]),
        "lift_gbm_hi": f2(lift["gbm_vs_glm_traditional"]["hi"]),
        "lift_gbm_glm": f2(lift["gbm_vs_glm_telematics"]["delta_gini"]),
        "lift_cur_glm": f2(lift["gbm_curated_vs_glm_telematics"]["delta_gini"]),
        "lift_gbm_cur": f2(lift["gbm_vs_gbm_curated"]["delta_gini"]),
        "lift_int": f2(lift["glm_interactions_vs_glm_telematics"]["delta_gini"], 3),
        "glm_share_of_lift": pc(lift["glm_telematics_vs_glm_traditional"]["delta_gini"]
                                / lift["gbm_vs_glm_traditional"]["delta_gini"]),
        "ae_gbm": f2(fm["gbm"]["ae"]),
        "dec_top_ae_lo": f2(min(d["ae"] for d in top2)),
        "dec_top_ae_hi": f2(max(d["ae"] for d in top2)),
        "dec_top_claims": pc(sum(d["claims"] for d in top2) / n_claims),
        "dec_rest_ae_lo": f2(min(d["ae"] for d in rest)),
        "dec_rest_ae_hi": f2(max(d["ae"] for d in rest)),
        "dec_rest_claims_lo": f"{min(d['claims'] for d in rest):.0f}",
        "dec_rest_claims_hi": f"{max(d['claims'] for d in rest):.0f}",
        "ae_glm": f2(fm["glm_telematics"]["ae"]),
        "ae_val_raw": f2(r["gbm"]["ae_before_recalibration"]["va"]),
        "cal_factor": f2(math.exp(cal["intercept"])), "cal_slope": f2(cal["slope"]),
        "gbm_rounds": f"{r['gbm']['best_iteration']:,}",
        "gbm_leaves": r["gbm"]["params"]["num_leaves"],
        "gbm_minleaf": r["gbm"]["params"]["min_data_in_leaf"],
        "int_terms": ", ".join(f"<code>{html.escape(t)}</code>"
                               for t in r["glm_interactions"]["terms"]),
        "dev_trad": f2(fm["glm_traditional"]["poisson_deviance"], 3),
        "dev_gbm": f2(fm["gbm"]["poisson_deviance"], 3),
        "share_disc": pc(prog["share_discounted"]),
        "off_balance": f2(prog["off_balance"]), "off_pct": pc(prog["off_balance"] - 1),
        "prem_change": pc(abs(prog["premium_change"])),
        "off_disc": f2(disc["off_balance"]), "off_disc_pct": pc(disc["off_balance"] - 1),
        "eff_text": _effective_text(eff),
        "ind_lo": f2(min(ind)), "ind_hi": f2(max(ind)),
        "max_disc": pc(1 - min(ind)),
        "t1_freq": f2(tiers["test"][0]["actual_freq"], 4),
        "t5_freq": f2(tiers["test"][-1]["actual_freq"], 3),
        "trad_freq": f2(tiers["test"][0]["trad_freq"], 3),
        "lr_before": f2(prog["loss_ratio_spread_before"]),
        "lr_after": f2(prog["loss_ratio_spread_after"]),
        "lost_trad": f2(fair["gini_lost_dropping_both"]["traditional_glm"], 3),
        "lost_gbm": f2(fair["gini_lost_dropping_both"]["gbm"], 3),
        "lost_trad_pct": pc(fair["gini_lost_dropping_both"]["traditional_glm"]
                            / fm["glm_traditional"]["gini"]),
        "lost_gbm_pct": pc(fair["gini_lost_dropping_both"]["gbm"] / fm["gbm"]["gini"], 1),
        "migration": pc(fair["migration_vs_all_factors"]["no_sex_no_credit"]["ubi_tier"]),
        "sex_auc_tm": f2(fair["proxy"]["sex_auc_from_telematics"]),
        "sex_auc_all": f2(fair["proxy"]["sex_auc_from_all_other"]),
        "credit_r2_tm": f2(fair["proxy"]["credit_r2_from_telematics"]),
        "ae_male_trad_nosex": f2(fair["ae_by_sex"]["no_sex_no_credit"]["traditional_glm"]["Male"]),
        "ae_fem_trad_nosex": f2(fair["ae_by_sex"]["no_sex_no_credit"]["traditional_glm"]["Female"]),
        "ae_male_gbm_nosex": f2(fair["ae_by_sex"]["no_sex_no_credit"]["gbm"]["Male"]),
        "ae_fem_gbm_nosex": f2(fair["ae_by_sex"]["no_sex_no_credit"]["gbm"]["Female"]),
        "pp_trad": f2(r["pure_premium"]["traditional"]["gini"][0]),
        "pp_gbm": f2(r["pure_premium"]["telematics_gbm"]["gini"][0]),
        "sev_glm": f2(r["severity"]["gamma_deviance_test"]["gamma_glm"]),
        "sev_gbm": f2(r["severity"]["gamma_deviance_test"]["gamma_gbm"]),
        "sev_const": f2(r["severity"]["gamma_deviance_test"]["constant"]),
        "claimants": f"{r['severity']['claimants_train']:,}",
        "elasticity": f2(facts["exposure_elasticity"]),
        "elasticity_lo": f2(facts["exposure_elasticity_ci"][0]),
        "elasticity_hi": f2(facts["exposure_elasticity_ci"][1]),
        "f_half": f2(term["half_year"], 3), "f_annual": f2(term["annual"], 3),
        "pct_half_max": f2(facts["days_driven_raw_p99_by_term"]["half_year"]),
        "pct_annual_max": f2(facts["days_driven_raw_p99_by_term"]["annual"]),
        "term_standard": pc(facts["share_on_standard_term"]),
        "mile_ratio": f"{facts['mileage_top_bottom_decile_ratio']:.0f}",
        "n_pol": f"{r['data']['policies']:,}", "freq": f2(r["data"]["frequency"], 3),
        "zero_share": pc(r["data"]["zero_claim_share"], 1),
        "shap_2": shap_top[1].lower(), "shap_3": shap_top[2].lower(),
        "thu_rank": _rank("Pct.drive.thr"),
        "rd_drivers": real["drivers"], "rd_claims": real["claims"],
        "rd_detect": f2(real["detectable_rate_ratio_80pct_power"]),
        "rd_km": f2(feats["km_per_week"]["rate_ratio_per_sd"]),
        "rd_km_lo": f2(feats["km_per_week"]["rr_lo"]),
        "rd_km_hi": f2(feats["km_per_week"]["rr_hi"]),
        "rd_hb": f2(feats["harsh_braking"]["rate_ratio_per_sd"]),
        "rd_hb_lo": f2(feats["harsh_braking"]["rr_lo"]),
        "rd_hb_hi": f2(feats["harsh_braking"]["rr_hi"]),
        **{f"{key}_dbl{sfx}": f2(real["fleet_per_doubling"][col][fld])
           for key, col in (("rd_km", "km_per_week"), ("rd_hb", "harsh_braking"),
                            ("rd_ha", "harsh_acceleration"))
           for sfx, fld in (("", "rate_ratio"), ("_lo", "lo"), ("_hi", "hi"))},
        **{f"{key}_dbl": f2(comp[col]["rate_ratio_per_doubling"])
           for key, col in (("syn_km", "km_per_week"), ("syn_hb", "harsh_braking"),
                            ("syn_ha", "harsh_acceleration"))},
        "rd_below": str(sum(real["fleet_per_doubling"][k]["hi"] < v["per_doubling_lo"]
                            for k, v in comp.items())),
        "rd_lane": f2(feats["lane_departure"]["rate_ratio_per_sd"]),
        "rd_tests": real["tests"],
        "cred_k": "∞" if cred["k"] is None else f"{cred['k']:,.0f}",
        "cred_z_lo": f2(min(z)), "cred_z_hi": f2(max(z)),
        "cred_moved": _moved_text(prog["factors"], prog["uncredible_factors"]),
        "glm_k": "∞" if glm["credibility"]["k"] is None else f"{glm['credibility']['k']:,.0f}",
        "glm_z_lo": f2(min(glm["credibility"]["z"].values())),
        "glm_z_hi": f2(max(glm["credibility"]["z"].values())),
        "glm_same_tier": pc(agree["same_tier"]), "glm_within_one": pc(agree["within_one"]),
        "gini_tiered_gbm": f2(agree["gini_tiered_gbm"]),
        "gini_tiered_glm": f2(agree["gini_tiered_glm"]),
        "gini_filed_gbm": f2(agree["gini_filed_gbm"]),
        "gini_filed_glm": f2(agree["gini_filed_glm"]),
        "glm_off_balance": f2(glm_prog["off_balance"]),
        "glm_share_disc": pc(glm_prog["share_discounted"]),
        "glm_filed": ", ".join(f"×{v:.2f}" for _, v in sorted(glm_prog["factors"].items(),
                                                             key=lambda kv: int(kv[0]))),
        "gbm_filed": ", ".join(f"×{v:.2f}" for _, v in sorted(prog["factors"].items(),
                                                             key=lambda kv: int(kv[0]))),
        "lost_glm": f2(fair["gini_lost_dropping_both"]["telematics_glm"], 3),
        "lost_glm_pct": pc(fair["gini_lost_dropping_both"]["telematics_glm"]
                           / fm["glm_telematics"]["gini"], 1),
        "ae_fem_glm_nosex": f2(glm_nosex["Female"]), "ae_male_glm_nosex": f2(glm_nosex["Male"]),
        "glm_migration": pc(fair["migration_vs_all_factors"]["no_sex_no_credit"]["glm_tier"]),
        "model_card_url": MODEL_CARD_URL,
        "dev_tel": f2(fm["glm_telematics"]["poisson_deviance"], 3),
        "run_seed": r["meta"]["seed"], "n_boot": f"{r['meta']['n_boot']:,}",
        "data_sha": r["meta"]["data_sha256"][:12],
        "run_date": r["meta"]["run_date"],
        "run_date_long": _long_date(r["meta"]["run_date"]),
        "author": AUTHOR, "pages_url": PAGES_URL, "portfolio_url": PORTFOLIO_URL,
        "social_image_url": SOCIAL_IMAGE_URL,
        "split_text": "/".join(f"{100 * r['data']['split_sizes'][k] / r['data']['policies']:.0f}"
                               for k in ("train", "val", "test")),
        "caps_text": f"{prog['policy']['floor']:.2f} to {prog['policy']['cap']:.2f}",
        "step_text": f"{prog['policy']['step']:.2f}",
        "versions": ", ".join(f"{k} {v}" for k, v in r["meta"]["versions"].items()),
        **{f"n_{k}": f"{v:,}" for k, v in (("train", r["data"]["split_sizes"]["train"]),
                                           ("val", r["data"]["split_sizes"]["val"]),
                                           ("test", r["data"]["split_sizes"]["test"]))},
        "mon_ae_lo": f2(C.MONITORING["ae_band"][0]), "mon_ae_hi": f2(C.MONITORING["ae_band"][1]),
        "mon_gini_drop": f2(C.MONITORING["gini_drop_alert"]),
        "mon_migration": pc(C.MONITORING["tier_migration_alert"]),
        "mon_psi": f2(C.MONITORING["psi_alert"]), "mon_cadence": C.MONITORING["cadence"],
        **_group_context(fair), **_monitor_context(r["monitoring"]),
        "plan_factors": r["filed_plan"]["factors"],
        "plan_drivers": f"{r['filed_plan']['test_drivers']:,}",
        "plan_agree": _agree_text(r["filed_plan"]),
        "metrics_rows": _metrics_rows(fm),
        "exhibit_rows": _exhibit_rows(tiers, prog, eff),
        "reports_url": REPO_URL + "/tree/main/reports",
        "repo": REPO_URL,
    }


def _count(n: int) -> str:
    return "none" if n == 0 else str(n)


def _agree_text(plan: dict) -> str:
    miss = plan["tier_disagreements"]
    return "every one" if miss == 0 else f"all but {miss:,}"


def _ci(r: dict, d: int = 2) -> str:
    return f"{r['ae']:.{d}f} [{r['lo']:.{d}f}, {r['hi']:.{d}f}]"


def _group_context(fair: dict) -> dict:
    """Actual-to-expected by driver group, with intervals, and the Gini lost with its interval."""
    out = {}
    for m, key in (("telematics_glm", "glm"), ("gbm", "gbm"), ("traditional_glm", "trad")):
        rows = fair["ae_by_group"]["no_sex_no_credit"][m]
        for sex, tag in (("Female", "fem"), ("Male", "male")):
            out[f"ae_{tag}_{key}_nosex_ci"] = _ci(next(r for r in rows if r["group"] == sex))
        for group, tag in (("Under 700", "low"), ("850+", "high")):
            out[f"ae_{tag}_{key}_ci"] = _ci(next(r for r in rows if r["group"] == group))
        _, lo, hi = fair["gini_lost_dropping_both_ci"][m]
        out[f"lost_{key}_ci"] = f"{lo:.3f} to {hi:.3f}".replace("-0.000", "0.000")
    for v, tag in (("all_factors", "all"), ("no_sex_no_credit", "none")):
        rows = fair["ae_by_group"][v]["telematics_glm"]
        for lo, hi, name in (("lo", "hi", "out"), ("family_lo", "family_hi", "family")):
            out[f"grp_{name}_{tag}"] = _count(sum(r[lo] > 1 or r[hi] < 1 for r in rows))
    rows = fair["ae_by_group"]["all_factors"]["telematics_glm"]
    wide = max(rows, key=lambda r: r["hi"] - r["lo"])
    label = {"Age": "drivers aged {}", "Credit score": "credit scores of {}",
             "Sex": "{} drivers", "Region": "{} drivers"}[wide["attribute"]]
    out.update(
        grp_n=len(rows), grp_out_all_cap=out["grp_out_all"].capitalize(),
        grp_widest=label.format(wide["group"].replace("-", "–")).replace("of Under", "under"),
        grp_widest_lo=f2(wide["lo"]), grp_widest_hi=f2(wide["hi"]),
        group_rows_md="\n".join(f"| {r['attribute']}: {r['group']} | {r['drivers']:,} | "
                                f"{r['claims']:.0f} | {_ci(r)} |" for r in rows))
    return out


def _monitor_context(mon: dict) -> dict:
    p, rows = mon["performance"], mon["review"]
    t1, t5 = p["power"]["1"], p["power"]["5"]
    status = [r["status"] for r in rows]
    return {
        "mon_sims": f"{p['simulations']:,}", "mon_drivers": f"{p['drivers']:,}",
        "mon_cells": p["cells"], "mon_fa_fixed": pc(p["false_alarm_fixed_band"], 1),
        "mon_fa_rule": pc(p["false_alarm_rule"], 1),
        "mon_t1_claims": f"{t1['expected_claims']:.0f}", "mon_t1_double": pc(t1["2"]),
        "mon_t5_claims": f"{t5['expected_claims']:.0f}", "mon_t5_quarter": pc(t5["1.25"]),
        "mon_t5_half": pc(t5["1.5"]), "mon_n_checks": len(rows),
        "mon_n_review": _count(status.count("review")),
        "mon_n_few": _count(status.count("too few claims")),
        "monitor_rows": _monitor_rows(rows)}


def _monitor_rows(rows: list[dict]) -> str:
    """The review as the page shows it: the book, each tier and the ranking in full, then one
    line each for the driver groups (charted above) and the inputs. The full table is in
    ``reports/tables/monitoring_review_test.csv``."""
    ae = [r for r in rows if r["check"] == "Actual-to-expected"]
    main = [r for r in ae if r["cell"] == "Whole book" or r["cell"].startswith("Tier")]
    grp = [r for r in ae if r not in main]
    drift = [r for r in rows if r["check"].startswith("Input drift")]

    def result(rs: list[dict]) -> str:
        n = [r["status"] for r in rs]
        parts = [f"{n.count(s)} {s}" for s in ("review", "too few claims", "no alert") if s in n]
        return parts[0].split(" ", 1)[1] if len(parts) == 1 else ", ".join(parts)

    out = [(f"Actual-to-expected: {r['cell'].replace('Whole', 'whole')}",
            f2(r["value"]), f"{r['lo']:.2f}–{r['hi']:.2f}", r["limit"], r["status"]) for r in main]
    out.append((f"Actual-to-expected: {len(grp)} driver groups",
                f"{min(r['value'] for r in grp):.2f}–{max(r['value'] for r in grp):.2f}", "–",
                grp[0]["limit"], result(grp)))
    out += [("Gini", f2(r["value"]), f"{r['lo']:.2f}–{r['hi']:.2f}",
             r["limit"], r["status"]) for r in rows if r["check"] == "Gini"]
    top = max(drift, key=lambda r: r["value"])
    out.append((f"Input drift (PSI): largest of {len(drift)} inputs", f2(top["value"], 3), "–",
                top["limit"], result(drift)))
    return "\n".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
                     for r in out)


def _effective_text(eff: dict) -> str:
    """'Tier 1-4 drivers pay x0.86 of today's rate and Tier 5 x1.53', grouping equal factors."""
    tiers = sorted(eff, key=int)
    groups: list[list[str]] = []
    for t in tiers:
        if groups and round(eff[groups[-1][-1]], 2) == round(eff[t], 2):
            groups[-1].append(t)
        else:
            groups.append([t])
    parts = [(f"Tier {g[0]}" if len(g) == 1 else f"Tier {g[0]}–{g[-1]}") + f" ×{eff[g[0]]:.2f}"
             for g in groups]
    parts[0] = parts[0].replace(" ×", " drivers pay ×", 1) + " of today's rate"
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]


def _moved_text(new: dict, old: dict) -> str:
    """Tiers whose filed factor credibility changed, e.g. 'Tier 4 (×0.80 → ×0.90)'."""
    moved = [f"Tier {t} (×{old[t]:.2f} → ×{new[t]:.2f})" for t in sorted(new, key=int)
             if round(new[t], 2) != round(old[t], 2)]
    return ", ".join(moved) if moved else "no tier"


def _exhibit_rows(tiers: dict, prog: dict, eff: dict) -> str:
    """The filed plan as a rating exhibit: indication, credibility and filed factor (set on
    validation), then what each tier pays (``eff``, from ``context()``, which covers runs that
    predate ``effective_factors``) and its loss ratio relative to the book (test)."""
    va = {r["tier"]: r for r in tiers["validation"]}
    rows = []
    for te in tiers["test"]:
        t, k = te["tier"], str(te["tier"])
        v = va[t]
        lr0, lr1 = prog["relative_loss_ratio_before"][k], prog["relative_loss_ratio_after"][k]
        rows.append(
            f"<tr><td>Tier {t}</td><td>{100 * te['share_drivers']:.1f}%</td>"
            f"<td>×{v['indicated_factor']:.2f}</td><td>{v['Z_bs']:.2f}</td>"
            f"<td>×{v['credible_factor']:.2f}</td><td><b>×{prog['factors'][k]:.2f}</b></td>"
            f"<td>×{eff[k]:.2f}</td><td>{lr0:.2f} → {lr1:.2f}</td></tr>")
    return "\n".join(rows)


def _metrics_rows(fm: dict) -> str:
    order = ["glm_traditional", "glm_telematics", "glm_interactions", "gbm_traditional",
             "gbm_curated", "gbm"]
    rows = []
    for k in order:
        m = fm[k]
        rows.append(
            f"<tr><td>{html.escape(m['label'])}</td><td>{m['poisson_deviance']:.3f}</td>"
            f"<td>{m['gini']:.3f}</td><td>{m['gini_lo']:.2f}–{m['gini_hi']:.2f}</td>"
            f"<td>{m['ae']:.3f}</td><td>{m['auc_any_claim']:.3f}</td></tr>")
    return "\n".join(rows)


TEMPLATE = (ASSETS / "page.html")


def fill(template: str, ctx: dict) -> str:
    for k, v in ctx.items():
        template = template.replace("[[" + k + "]]", str(v))
    if "[[" in template:
        start = template.index("[[")
        raise KeyError(f"unfilled placeholder near: {template[start:start + 40]}")
    return template


def _render(name: str, ctx: dict | None, out_dir: Path) -> Path:
    out = Path(out_dir) / name
    out.write_text(fill((ASSETS / name).read_text(encoding="utf-8"), ctx or context()),
                   encoding="utf-8")
    return out


def build_memo(ctx: dict | None = None, out_dir: Path = C.REPORTS) -> Path:
    """Write ``reports/memo.md`` from its template, so the memo's numbers match the run."""
    return _render("memo.md", ctx, out_dir)


def build_model_card(ctx: dict | None = None, out_dir: Path = C.REPORTS) -> Path:
    """Write ``reports/model_card.md`` from its template, with the run's numbers."""
    return _render("model_card.md", ctx, out_dir)


def build(out: Path = OUT, reports: Path = C.REPORTS) -> Path:
    """Write the page to ``out`` (with a ``.nojekyll`` beside it) and the memo and model card
    to ``reports``. Tests pass temporary paths so a run never rewrites the committed files."""
    out, ctx = Path(out), context()
    page = fill(TEMPLATE.read_text(encoding="utf-8"), ctx)
    build_memo(ctx, reports)
    build_model_card(ctx, reports)
    payload = {
        "labels": {**LABELS, **{f: feature_label(f) for f in _all_features()}},
        "chart1": _load("chart1_frequency_by_band"), "chart2": _load("chart2_lorenz"),
        "chart3": _load("chart3_double_lift"), "chart4": _load("chart4_calibration"),
        "chart5": {**_slim_beeswarm(_load("chart5_shap")), "importance": _importance()},
        "chart6": _load("chart6_tiers_fairness"), "pdp": _slim_ice(_load("pdp_glm_vs_gbm")),
        "chart9": _load("chart9_ae_by_group"),
        "realdata": _load("real_data_check"), "rate": _load("rate_a_driver"),
    }
    data_js = "window.CASE_DATA = " + json.dumps(payload, separators=(",", ":")) + ";"
    page = page.replace("/*__STYLE__*/", (ASSETS / "style.css").read_text(encoding="utf-8"))
    page = page.replace("/*__DATA__*/", data_js.replace("</", "<\\/"))
    page = page.replace("/*__CHARTS__*/", (ASSETS / "charts.js").read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    (out.parent / ".nojekyll").touch()
    return out


def _slim_beeswarm(d: dict) -> dict:
    """Round the beeswarm's per-point values for the page only (reports/ keeps full precision).

    Each point is drawn, never printed: 0.001 on the SHAP axis is far below a pixel and two
    decimals are plenty for a colour ramp. This is most of the page's weight, so rounding it
    halves the download. The per-driver waterfalls, which print SHAP values, are untouched.
    """
    feats = [{**f, "shap": [round(v, 3) for v in f["shap"]],
              "value_norm": [round(v, 2) for v in f["value_norm"]]} for f in d["features"]]
    return {**d, "features": feats}


def _slim_ice(d: dict) -> dict:
    """Round the ICE curves (drawn as faint lines, never printed) to 4 significant figures for
    the page; the values are claim frequencies near 0.002, so fixed decimals would cost
    accuracy."""
    return {k: {**v, "ice": [[float(f"{x:.4g}") for x in c] for c in v["ice"]]} if "ice" in v
                else v for k, v in d.items()}


def _rank(feature: str) -> int:
    """1-based position of a feature in the GBM's global SHAP importance."""
    return [r["feature"] for r in _importance(None)].index(feature) + 1


def _importance(n: int | None = 20) -> list[dict]:
    import pandas as pd

    t = pd.read_csv(C.REPORTS / "tables" / "shap_importance.csv")
    return json.loads((t if n is None else t.head(n)).to_json(orient="records"))


def _all_features() -> list[str]:
    return [f["feature"] for f in _load("chart5_shap")["features"]] + [
        s["feature"] for d in _load("chart5_shap")["drivers"] for s in d["steps"]]


if __name__ == "__main__":
    print(f"wrote {build()}, {C.REPORTS / 'memo.md'} and {C.REPORTS / 'model_card.md'}")
