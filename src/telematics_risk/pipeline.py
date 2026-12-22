"""End-to-end run: data -> GLMs -> GBM -> severity -> explain -> tiers -> fairness.

Writes every reported number to ``reports/results.json``, tables to ``reports/tables`` and
the data behind each case-study chart to ``reports/figures/data``. Nothing is hand-typed:
the memo and README quote these files.

Sample discipline: models are fit on train (with 5-fold CV inside train for GBM tuning);
validation is used for GBM early stopping, GBM rebalancing and tier indications; every
reported metric is on the untouched test set.

Usage: ``python -m telematics_risk.pipeline [--fast]``
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd

from . import config as C
from . import data, explain, fairness, glm_score, monitor, tiers
from . import evaluate as E
from . import features as F
from .models import gbm as G
from .models import glm as L
from .rating_plan import PLAN_FILE, FiledPlan

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*DataFrame is highly fragmented.*")

TABLES = C.REPORTS / "tables"
CHART_DATA = C.FIGURES / "data"
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def dump(obj, name: str) -> None:
    CHART_DATA.mkdir(parents=True, exist_ok=True)
    with open(CHART_DATA / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return round(float(o), 6)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _round(d, nd=4):
    if isinstance(d, dict):
        return {k: _round(v, nd) for k, v in d.items()}
    if isinstance(d, list):
        return [_round(v, nd) for v in d]
    if isinstance(d, (float, np.floating)):
        return round(float(d), nd)
    return d


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", double_precision=6))


def lorenz_points(y, mu, w, n=101):
    x, c = E.lorenz_curve(y, mu, w)
    grid = np.linspace(0, 1, n)
    return {"x": grid.tolist(), "y": np.interp(grid, x, c).tolist()}


def eda_bands(df: pd.DataFrame) -> dict:
    """Chart 1: observed claim frequency by telematics band (training data only)."""
    out = {}
    specs = {
        "annual_miles": (F.ANNUAL_MILES, [0, 2_000, 4_000, 6_000, 8_000, 10_000, 12_500,
                                           15_000, 20_000, np.inf]),
        "harsh_brake": ("Brake.08miles", [-0.1, 0, 2, 5, 10, 20, 40, np.inf]),
        "rush_hour_share": ("tm_rush_share", [-0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 1.01]),
    }
    for key, (col, edges) in specs.items():
        b = pd.cut(df[col], edges)
        g = df.groupby(b, observed=True).agg(policies=(C.CLAIM_COUNT, "size"),
                                             claims=(C.CLAIM_COUNT, "sum"),
                                             exposure=("exposure", "sum"))
        g["freq"] = g.claims / g.exposure
        se = np.sqrt(g.claims.clip(lower=1)) / g.exposure  # Poisson standard error
        g["lo"], g["hi"] = (g.freq - 1.96 * se).clip(lower=0), g.freq + 1.96 * se
        g["share"] = g.policies / g.policies.sum()
        out[key] = {"column": col, "bands": [_band_label(iv, key) for iv in g.index],
                    **{k: g[k].tolist() for k in ("policies", "claims", "exposure", "freq",
                                                   "lo", "hi", "share")}}
    out["portfolio_freq"] = float(df[C.CLAIM_COUNT].sum() / df.exposure.sum())
    return out


def _band_label(iv: pd.Interval, key: str) -> str:
    lo, hi = iv.left, iv.right
    if key == "annual_miles":
        if np.isinf(hi):
            return f"{lo / 1000:.0f}k+"
        return f"{lo / 1000:g}-{hi / 1000:g}k"
    if key == "harsh_brake":
        if hi == 0:
            return "0"
        if lo < 0:
            return "0"
        return f">{lo:.0f}" if np.isinf(hi) else f"{max(lo, 0) + 1:.0f}-{hi:.0f}"
    return f"{max(lo, 0) * 100:.0f}-{min(hi, 1) * 100:.0f}%"


def run_meta(n_boot: int) -> dict:
    """Settings a reader needs to reproduce the run, including the library versions."""
    import lightgbm
    import scipy
    import shap
    import sklearn
    import statsmodels
    return {"seed": C.SEED, "data_sha256": C.DATA_SHA256, "n_boot": n_boot,
            "run_date": dt.datetime.now(dt.timezone.utc).date().isoformat(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "statsmodels": statsmodels.__version__,
                         "lightgbm": lightgbm.__version__,
                         "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
                         "shap": shap.__version__}}


def main(fast: bool = False, n_boot: int | None = None) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    n_boot = n_boot or (100 if fast else 1000)
    res: dict = {"meta": run_meta(n_boot)}

    # ---------------------------------------------------------------- data
    df = data.load()
    parts = data.split(df)
    fp = F.FeaturePipeline().fit(parts["train"])
    tr, va, te = (fp.transform(parts[k]) for k in ("train", "val", "test"))
    y = {k: d[C.CLAIM_COUNT].to_numpy(float) for k, d in (("tr", tr), ("va", va), ("te", te))}
    w = {k: d["exposure"].to_numpy(float) for k, d in (("tr", tr), ("va", va), ("te", te))}
    res["data"] = {
        "policies": len(df), "columns": int(df.shape[1] - 2),
        "traditional_features": len(C.TRADITIONAL), "telematics_features": len(C.TELEMATICS),
        "claim_count_dist": df[C.CLAIM_COUNT].value_counts().sort_index().to_dict(),
        "zero_claim_share": float((df[C.CLAIM_COUNT] == 0).mean()),
        "exposure_years": float(df.exposure.sum()),
        "frequency": float(df[C.CLAIM_COUNT].sum() / df.exposure.sum()),
        "claimants": int((df[C.CLAIM_COUNT] > 0).sum()),
        "claimants_with_amount": int((df[C.CLAIM_AMOUNT] > 0).sum()),
        "split_sizes": {k: len(v) for k, v in parts.items()},
        "pooled_territories": sorted(set(df.Territory.astype(str)) - fp.territories_),
        "caps": _round(fp.capper.limits_, 2),
    }
    dump(eda_bands(tr), "chart1_frequency_by_band")
    log("data ready")

    # ---------------------------------------------------------------- GLMs
    preds: dict[str, dict[str, np.ndarray]] = {}
    glm_trad = L.frequency_glm(C.TRADITIONAL, telematics=False).fit(tr, y["tr"], w["tr"])
    glm_tel = L.frequency_glm(C.TRADITIONAL, telematics=True).fit(tr, y["tr"], w["tr"])
    for name, m in (("glm_traditional", glm_trad), ("glm_telematics", glm_tel)):
        preds[name] = {"va": m.predict(va, w["va"]), "te": m.predict(te, w["te"])}
    log("GLMs fit")

    # ---------------------------------------------------------------- GBM
    gbm_feats = F.gbm_features(C.TRADITIONAL, telematics=True)
    gbm = G.PoissonGBM(gbm_feats)
    if fast:
        gbm.params.update({"num_leaves": 15, "min_data_in_leaf": 300, "lambda_l2": 10.0})
    else:
        gbm.tune(tr, y["tr"], w["tr"])
        gbm.cv_results_.to_csv(TABLES / "gbm_cv_grid.csv", index=False)
    gbm.fit(tr, y["tr"], w["tr"], va, y["va"], w["va"])
    raw_ae = {k: float(y[k].sum() / (w[k] * np.exp(gbm.raw_log_rate(d))).sum())
              for k, d in (("tr", tr), ("va", va))}
    raw_te = w["te"] * np.exp(gbm.raw_log_rate(te))
    cal = gbm.calibrate(va, y["va"], w["va"])
    preds["gbm"] = {"va": gbm.predict(va, w["va"]), "te": gbm.predict(te, w["te"])}
    res["gbm"] = {"params": gbm.params, "best_iteration": gbm.booster_.best_iteration,
                  "recalibration": cal, "ae_before_recalibration": raw_ae,
                  "test_deciles_before_recalibration": records(
                      E.lift_table(y["te"], raw_te, w["te"])),
                  "monotone": {f: v for f, v in G.MONOTONE.items() if f in gbm_feats}}
    log(f"GBM fit: {gbm.params}, {gbm.booster_.best_iteration} rounds, recal {cal}")

    # Same flexibility, no driving data, tuned the same way: the like-for-like baseline. Without
    # it, the GBM's lift over the traditional GLM would credit telematics with what boosting adds.
    gbm_trad = G.PoissonGBM(F.gbm_features(C.TRADITIONAL, telematics=False))
    if fast:
        gbm_trad.params.update(gbm.params)
    else:
        gbm_trad.tune(tr, y["tr"], w["tr"])
        gbm_trad.cv_results_.to_csv(TABLES / "gbm_traditional_cv_grid.csv", index=False)
    gbm_trad.fit(tr, y["tr"], w["tr"], va, y["va"], w["va"])
    gbm_trad.calibrate(va, y["va"], w["va"])
    preds["gbm_traditional"] = {"va": gbm_trad.predict(va, w["va"]),
                                "te": gbm_trad.predict(te, w["te"])}
    res["gbm_traditional"] = {"params": gbm_trad.params,
                              "best_iteration": gbm_trad.booster_.best_iteration}
    log("traditional-only GBM fit")

    # Same flexibility, curated features: splits the GBM's edge over the telematics GLM into
    # "model flexibility" and "the extra raw device fields".
    cur_feats = C.TRADITIONAL + F.CURATED_TELEMATICS
    gbm_cur = G.PoissonGBM(cur_feats, params=dict(gbm.params))
    gbm_cur.fit(tr, y["tr"], w["tr"], va, y["va"], w["va"])
    gbm_cur.calibrate(va, y["va"], w["va"])
    preds["gbm_curated"] = {"va": gbm_cur.predict(va, w["va"]),
                            "te": gbm_cur.predict(te, w["te"])}
    log("curated GBM fit")

    # ---------------------------------------------------------------- GLM + GBM interactions
    pairs = explain.top_interactions(gbm, tr, n=300 if fast else 800)
    pairs.to_csv(TABLES / "gbm_top_interactions.csv", index=False)
    inter_terms = explain.glm_interaction_terms(pairs, n_terms=3)
    glm_int = L.frequency_glm(C.TRADITIONAL, telematics=True, interactions=inter_terms)
    glm_int.fit(tr, y["tr"], w["tr"])
    preds["glm_interactions"] = {"va": glm_int.predict(va, w["va"]),
                                 "te": glm_int.predict(te, w["te"])}
    res["glm_interactions"] = {"terms": inter_terms, "top_pairs": records(pairs)}
    log(f"GLM + interactions: {inter_terms}")

    # ---------------------------------------------------------------- frequency metrics
    labels = {"glm_traditional": "GLM, traditional factors",
              "glm_telematics": "GLM, traditional + telematics",
              "glm_interactions": "GLM + top GBM interactions",
              "gbm_traditional": "LightGBM, traditional factors",
              "gbm_curated": "LightGBM, GLM's curated features",
              "gbm": "LightGBM, all telematics fields"}
    metrics = {}
    for name in labels:
        metrics[name] = E.summarize(y["te"], preds[name]["te"], w["te"], n_boot=n_boot)
        metrics[name]["label"] = labels[name]
        metrics[name]["n_params"] = (
            int(len(m.result_.params)) if (m := {"glm_traditional": glm_trad,
                                                  "glm_telematics": glm_tel,
                                                  "glm_interactions": glm_int}.get(name))
            else None)
    res["frequency_metrics"] = _round(metrics)
    lifts = {}
    for new, base in (("glm_telematics", "glm_traditional"), ("gbm", "glm_traditional"),
                      ("gbm", "glm_telematics"), ("glm_interactions", "glm_telematics"),
                      ("gbm_curated", "glm_telematics"), ("gbm", "gbm_curated"),
                      ("gbm", "gbm_traditional"), ("gbm_traditional", "glm_traditional")):
        g, lo, hi = E.gini_lift(y["te"], preds[new]["te"], preds[base]["te"], w["te"],
                                n_boot=n_boot)
        lifts[f"{new}_vs_{base}"] = {"delta_gini": g, "lo": lo, "hi": hi}
    res["gini_lift"] = _round(lifts)
    pd.DataFrame(metrics).T.to_csv(TABLES / "frequency_metrics.csv")

    dump({"models": [{"key": k, "label": labels[k], "gini": metrics[k]["gini"],
                      **lorenz_points(y["te"], preds[k]["te"], w["te"])}
                     for k in ("glm_traditional", "glm_telematics", "gbm")]},
         "chart2_lorenz")
    dl = E.double_lift(y["te"], preds["gbm"]["te"], preds["glm_telematics"]["te"], w["te"])
    dump({"model_a": labels["gbm"], "model_b": labels["glm_telematics"], "bins": records(dl)},
         "chart3_double_lift")
    calib = {k: records(E.lift_table(y["te"], preds[k]["te"], w["te"]))
             for k in ("gbm", "glm_telematics", "glm_traditional")}
    dump({"chosen": "gbm", "labels": labels, "deciles": calib,
          "overall_ae": {k: metrics[k]["ae"] for k in calib}}, "chart4_calibration")
    log("frequency metrics done")

    # ---------------------------------------------------------------- severity
    cl = {k: d[d[C.CLAIM_AMOUNT] > 0] for k, d in (("tr", tr), ("va", va), ("te", te))}
    sev_y = {k: (d[C.CLAIM_AMOUNT] / d[C.CLAIM_COUNT]).to_numpy() for k, d in cl.items()}
    sev_w = {k: d[C.CLAIM_COUNT].to_numpy(float) for k, d in cl.items()}
    sev_glm = L.severity_glm().fit(cl["tr"], sev_y["tr"], weights=sev_w["tr"])
    sev_glm_tel = L.severity_glm(telematics=True).fit(cl["tr"], sev_y["tr"], weights=sev_w["tr"])
    sev_gbm = G.severity_gbm(gbm_feats)
    sev_gbm.fit(cl["tr"], sev_y["tr"], None, cl["va"], sev_y["va"], None, weight=sev_w["tr"],
                val_weight=sev_w["va"])
    sev_gbm.calibrate(cl["va"], sev_y["va"], weight=sev_w["va"], slope=False)
    mean_sev = float(np.sum(sev_w["tr"] * sev_y["tr"]) / np.sum(sev_w["tr"]))
    res["severity"] = _round({
        "claimants_train": len(cl["tr"]), "claimants_test": len(cl["te"]),
        "mean_severity_train": mean_sev,
        "gamma_deviance_test": {
            "constant": E.gamma_deviance(sev_y["te"], np.full(len(cl["te"]), mean_sev),
                                         sev_w["te"]),
            "gamma_glm": E.gamma_deviance(sev_y["te"], sev_glm.predict(cl["te"]), sev_w["te"]),
            "gamma_glm_telematics": E.gamma_deviance(sev_y["te"], sev_glm_tel.predict(cl["te"]),
                                                     sev_w["te"]),
            "gamma_gbm": E.gamma_deviance(sev_y["te"], sev_gbm.predict(cl["te"]), sev_w["te"]),
        },
        "gbm_best_iteration": sev_gbm.booster_.best_iteration,
    }, 3)
    # Pure premium = frequency x share of claims paid x severity. Frequency counts claims
    # closed without payment, but severity is fitted on paid claims only.
    paid = float(cl["tr"][C.CLAIM_COUNT].sum() / tr[C.CLAIM_COUNT].sum())
    res["severity"]["paid_claim_share_train"] = round(paid, 4)
    losses_te = te[C.CLAIM_AMOUNT].to_numpy(float)
    pp = {"traditional": paid * preds["glm_traditional"]["te"] * sev_glm.predict(te),
          "telematics_glm": paid * preds["glm_telematics"]["te"] * sev_glm_tel.predict(te),
          "telematics_gbm": paid * preds["gbm"]["te"] * sev_gbm.predict(te)}
    res["pure_premium"] = _round({
        k: {"gini": E.bootstrap(E.gini, (losses_te, v, w["te"]), n=n_boot),
            "loss_to_premium": float(losses_te.sum() / v.sum())} for k, v in pp.items()})
    log("severity done")

    # ---------------------------------------------------------------- explain
    rng = np.random.default_rng(C.SEED)
    te_sample = te.iloc[rng.choice(len(te), size=min(3000, len(te)), replace=False)]
    imp, sv, base = explain.shap_importance(gbm, te_sample)
    imp.to_csv(TABLES / "shap_importance.csv", index=False)
    top = imp.feature.head(12).tolist()
    idx = [gbm_feats.index(f) for f in top]
    bee_rows = rng.choice(len(te_sample), size=min(1200, len(te_sample)), replace=False)
    bee = []
    for f, j in zip(top, idx, strict=True):
        vals = te_sample[f]
        if f in C.CATEGORICAL:
            codes = vals.astype("category").cat.codes.to_numpy(float)
            norm = codes / max(codes.max(), 1)
        else:
            v = vals.to_numpy(float)
            lo, hi = np.nanpercentile(v, [2, 98])
            norm = np.clip((v - lo) / (hi - lo if hi > lo else 1), 0, 1)
        bee.append({"feature": f, "mean_abs_shap": float(imp.loc[imp.feature == f,
                                                                    "mean_abs_shap"].iloc[0]),
                    "shap": sv[bee_rows, j].tolist(), "value_norm": norm[bee_rows].tolist()})

    # Waterfalls: 8 drivers per tier for the interactive picker.
    te_mu_full, te_mu_trad = preds["gbm"]["te"], preds["glm_traditional"]["te"]
    rel_te = tiers.telematics_relativity(te_mu_full, te_mu_trad)
    rel_va = tiers.telematics_relativity(preds["gbm"]["va"], preds["glm_traditional"]["va"])
    edges = tiers.fit_edges(rel_va)
    tier_va, tier_te = tiers.assign(rel_va, edges), tiers.assign(rel_te, edges)
    pos = {pid: i for i, pid in enumerate(te.policy_id)}
    sample_tiers = tier_te[[pos[p] for p in te_sample.policy_id]]
    drivers = []
    for t in range(1, 6):
        cand = np.flatnonzero(sample_tiers == t)
        for i in rng.choice(cand, size=min(8, len(cand)), replace=False):
            row = te_sample.iloc[i]
            wf = explain.waterfall(gbm, sv[i], base, row)
            wf.update({"driver": f"T{t}-{int(row.policy_id)}", "tier": t,
                       "telematics_relativity": float(rel_te[pos[row.policy_id]]),
                       "traditional_freq": float(te_mu_trad[pos[row.policy_id]]
                                                 / row.exposure)})
            drivers.append(wf)
    dump({"base_log_freq": base, "features": bee, "drivers": drivers}, "chart5_shap")

    pdp = {}
    grids = {
        "tm_annual_miles": np.linspace(500, fp.capper.limits_[F.ANNUAL_MILES], 30),
        "Brake.08miles": np.linspace(0, fp.capper.limits_["Brake.08miles"], 25),
        "Accel.08miles": np.linspace(0, fp.capper.limits_["Accel.08miles"], 25),
        F.DAYS_SHARE: np.linspace(0.02, 1.0, 25),
        "Credit.score": np.linspace(500, 900, 25),
    }
    for f, grid in grids.items():
        d = explain.partial_dependence(gbm, te, f, grid)
        d["glm_relativity"] = explain.glm_relativity(glm_tel, te, f, grid)
        pdp[f] = d
    dump(pdp, "pdp_glm_vs_gbm")
    log("explain done")

    # ---------------------------------------------------------------- tiers
    # Base premium = traditional frequency x traditional severity (a stand-in for the filed
    # rate); losses = observed claim amounts. Two tierings share one pricing path: the GBM
    # relativity (the page's main result) and the telematics GLM's own telematics block (what
    # a filed plan would tier on).
    sev_pred = {k: sev_glm.predict(d) for k, d in (("va", va), ("te", te))}
    policies = {"surcharge_and_discount": tiers.BandPolicy(),
                "discount_only": tiers.BandPolicy(discount_only=True)}
    base_prem_te = preds["glm_traditional"]["te"] * sev_pred["te"]
    losses = {"va": va[C.CLAIM_AMOUNT].to_numpy(), "te": te[C.CLAIM_AMOUNT].to_numpy()}

    def sample(split: str, tier: np.ndarray, model: str) -> tiers.Sample:
        return tiers.Sample(tier=tier, y=y[split], trad=preds["glm_traditional"][split],
                            model=preds[model][split], w=w[split], losses=losses[split])

    def tier_result(edges_: tuple, priced: dict) -> dict:
        return {"edges": list(edges_), "quantiles": list(tiers.TIER_QUANTILES),
                "credibility": priced["credibility"], "programs": priced["programs"],
                "validation": records(priced["validation"]), "test": records(priced["test"])}

    gbm_priced = tiers.price_tiers(sample("va", tier_va, "gbm"), sample("te", tier_te, "gbm"),
                                   base_prem_te, policies)
    gbm_priced["validation"].to_csv(TABLES / "tiers_validation.csv", index=False)
    gbm_priced["test"].to_csv(TABLES / "tiers_test.csv", index=False)
    res["tiers"] = _round(tier_result(edges, gbm_priced))

    ref = glm_score.reference(va)
    glm_c = glm_score.normalizer(glm_score.block_log_relativities(glm_tel, va, ref),
                                 preds["glm_traditional"]["va"])
    glm_s = {k: glm_score.score(glm_score.block_log_relativities(glm_tel, d, ref), glm_c)
             for k, d in (("va", va), ("te", te))}
    glm_edges = tiers.fit_edges(glm_s["va"])
    glm_tier = {k: tiers.assign(v, glm_edges) for k, v in glm_s.items()}
    glm_priced = tiers.price_tiers(sample("va", glm_tier["va"], "glm_telematics"),
                                   sample("te", glm_tier["te"], "glm_telematics"),
                                   base_prem_te, policies)
    glm_priced["validation"].to_csv(TABLES / "glm_tiers_validation.csv", index=False)
    glm_priced["test"].to_csv(TABLES / "glm_tiers_test.csv", index=False)

    def tiered_gini(tier: np.ndarray, priced: dict, filed: bool = False) -> float:
        """Test Gini of the traditional rate times the tier factor: the credibility-weighted
        factor, or (filed=True) the capped factor of the surcharge-and-discount plan."""
        f = (priced["programs"]["surcharge_and_discount"]["factors"] if filed else
             dict(zip(priced["validation"].tier, priced["validation"].credible_factor,
                      strict=True)))
        return E.gini(y["te"], preds["glm_traditional"]["te"] * np.vectorize(f.get)(tier),
                      w["te"])

    agreement = {"same_tier": float(np.mean(glm_tier["te"] == tier_te)),
                 "within_one": float(np.mean(np.abs(glm_tier["te"] - tier_te) <= 1)),
                 "gini_tiered_gbm": tiered_gini(tier_te, gbm_priced),
                 "gini_tiered_glm": tiered_gini(glm_tier["te"], glm_priced),
                 "gini_filed_gbm": tiered_gini(tier_te, gbm_priced, filed=True),
                 "gini_filed_glm": tiered_gini(glm_tier["te"], glm_priced, filed=True)}
    res["glm_tiers"] = _round({**tier_result(glm_edges, glm_priced), "normalizer": glm_c,
                               "agreement": agreement})
    curves = glm_score.curves(glm_tel, va, ref)
    v_tab = glm_priced["validation"]
    dump({"model": labels["glm_telematics"], "normalizer": glm_c, "features": curves,
          "edges": list(glm_edges),
          "tiers": [{"tier": int(r.tier), "indicated": r.indicated_factor,
                     "predicted": r.predicted_factor, "z": r.Z_bs, "credible": r.credible_factor}
                    for r in v_tab.itertuples()],
          "programs": {k: {"factors": p["factors"], "off_balance": p["off_balance"]}
                       for k, p in glm_priced["programs"].items()},
          "presets": glm_score.presets(glm_tel, te, glm_s["te"], glm_tier["te"], ref, curves,
                                       glm_c),
          "agreement": res["glm_tiers"]["agreement"], "base_premium": 1000},
         "rate_a_driver")
    log("tiers done")

    # ---------------------------------------------------------------- the filed plan, saved
    plan = FiledPlan.build(glm_tel, tr, fp, va, glm_s["va"], glm_edges, glm_priced["programs"],
                           {"model": labels["glm_telematics"], "run_date": res["meta"]["run_date"],
                            "data_sha256": C.DATA_SHA256})
    plan.spec["monitoring_baseline"] = monitor.baseline(
        va, glm_tier["va"], y["va"], preds["glm_telematics"]["va"], w["va"])
    plan = FiledPlan.load(plan.save(C.REPORTS / PLAN_FILE))
    # price the raw test file with the saved plan: it must agree with the fitted model
    scored = plan.score(parts["test"])
    st = scored.table
    res["filed_plan"] = {
        "test_drivers": len(st), "not_priced": int((st.problem != "").sum()),
        "factors": len(plan.spec["model"]["factors"]),
        "max_relative_error_score": float(np.max(np.abs(st.ubi_score / glm_s["te"] - 1))),
        "max_relative_error_expected": float(np.max(np.abs(
            st.expected_claims / preds["glm_telematics"]["te"] - 1))),
        "tier_disagreements": int((st.tier.to_numpy(int) != glm_tier["te"]).sum())}
    log(f"filed plan saved: {res['filed_plan']}")

    # ---------------------------------------------------------------- monitoring
    # Validation set the tiers, so it is the baseline and test is the first "period". Both come
    # from one population: a rule that sends something to review here is raising a false alarm.
    rv = monitor.review(plan.spec["monitoring_baseline"], scored.features, st.tier.to_numpy(int),
                        y["te"], st.expected_claims, w["te"], n_boot=n_boot)
    rv.to_csv(TABLES / "monitoring_review_test.csv", index=False)
    res["monitoring"] = {
        "thresholds": {k: list(v) if isinstance(v, tuple) else v
                       for k, v in C.MONITORING.items()},
        "review": records(rv),
        "performance": _round(monitor.rule_performance(
            scored.features, st.tier.to_numpy(int), st.expected_claims, n=200 if fast else 2000))}
    log("monitoring done")

    # ---------------------------------------------------------------- fairness
    fair = {"variants": {}, "tier_mix_by_sex": {}, "tier_mix_by_sex_glm": {}, "ae_by_sex": {}}
    tier_by_variant, mu_by_variant = {}, {}
    te_groups = fairness.groups(te)
    fair["ae_by_group"] = {}
    for vname, excluded in fairness.VARIANTS.items():
        trad = F.traditional_without(excluded)
        m_trad = (glm_trad if not excluded else
                  L.frequency_glm(trad, telematics=False).fit(tr, y["tr"], w["tr"]))
        if not excluded:
            m_gbm = gbm
        else:
            m_gbm = G.PoissonGBM(F.gbm_features(trad, telematics=True), params=dict(gbm.params))
            m_gbm.fit(tr, y["tr"], w["tr"], va, y["va"], w["va"])
            m_gbm.calibrate(va, y["va"], w["va"])
        # the filed model, refit the same way, tiered on its own telematics block
        m_tel = (glm_tel if not excluded else
                 L.frequency_glm(trad, telematics=True).fit(tr, y["tr"], w["tr"]))
        c_v = glm_score.normalizer(glm_score.block_log_relativities(m_tel, va, ref),
                                   m_trad.predict(va, w["va"]))
        s_v = {k: glm_score.score(glm_score.block_log_relativities(m_tel, d, ref), c_v)
               for k, d in (("va", va), ("te", te))}
        glm_tier_v = tiers.assign(s_v["te"], tiers.fit_edges(s_v["va"]))
        mu_tel = m_tel.predict(te, w["te"])
        mu_trad, mu_gbm = m_trad.predict(te, w["te"]), m_gbm.predict(te, w["te"])
        edges_v = tiers.fit_edges(tiers.telematics_relativity(m_gbm.predict(va, w["va"]),
                                                              m_trad.predict(va, w["va"])))
        g_trad = E.bootstrap(E.gini, (y["te"], mu_trad, w["te"]), n=n_boot)
        g_gbm = E.bootstrap(E.gini, (y["te"], mu_gbm, w["te"]), n=n_boot)
        tier_v = tiers.assign(tiers.telematics_relativity(mu_gbm, mu_trad), edges_v)
        # Quintile of total predicted frequency too, so migration reflects the whole price.
        total_rel = mu_gbm / w["te"]
        tier_by_variant[vname] = {"ubi": tier_v, "glm": glm_tier_v, "total": tiers.assign(
            total_rel, tiers.fit_edges(total_rel))}
        fair["variants"][vname] = {
            "excluded": list(excluded),
            "gini_traditional_glm": g_trad, "gini_gbm": g_gbm,
            "gini_telematics_glm": E.bootstrap(E.gini, (y["te"], mu_tel, w["te"]), n=n_boot),
            "telematics_gini_lift": g_gbm[0] - g_trad[0],
            "ae_gbm": E.actual_to_expected(y["te"], mu_gbm),
        }
        fair["tier_mix_by_sex"][vname] = {
            sex: tiers_dist.to_dict() for sex, tiers_dist in
            fairness.tier_mix_by_group(tier_v, te["Insured.sex"]).iterrows()}
        fair["tier_mix_by_sex_glm"][vname] = {
            sex: dist.to_dict() for sex, dist in
            fairness.tier_mix_by_group(glm_tier_v, te["Insured.sex"]).iterrows()}
        fair["ae_by_sex"][vname] = {
            "traditional_glm": fairness.ae_by_group(y["te"], mu_trad, te["Insured.sex"]).to_dict(),
            "gbm": fairness.ae_by_group(y["te"], mu_gbm, te["Insured.sex"]).to_dict(),
            "telematics_glm": fairness.ae_by_group(y["te"], mu_tel, te["Insured.sex"]).to_dict()}
        mu_by_variant[vname] = {"traditional_glm": mu_trad, "gbm": mu_gbm, "telematics_glm": mu_tel}
        fair["ae_by_group"][vname] = {m: fairness.ae_table(y["te"], mu, te_groups)
                                      for m, mu in mu_by_variant[vname].items()}
        log(f"fairness variant {vname} done")
    base_v = fair["variants"]["all_factors"]
    none_v = fair["variants"]["no_sex_no_credit"]
    fair["gini_lost_dropping_both"] = {
        "traditional_glm": base_v["gini_traditional_glm"][0] - none_v["gini_traditional_glm"][0],
        "gbm": base_v["gini_gbm"][0] - none_v["gini_gbm"][0],
        "telematics_glm": (base_v["gini_telematics_glm"][0]
                           - none_v["gini_telematics_glm"][0])}
    # the same loss with its paired bootstrap interval
    fair["gini_lost_dropping_both_ci"] = {
        m: E.gini_lift(y["te"], mu, mu_by_variant["no_sex_no_credit"][m], w["te"], n_boot=n_boot)
        for m, mu in mu_by_variant["all_factors"].items()}
    fair["migration_vs_all_factors"] = {
        v: {"ubi_tier": fairness.migration(tier_by_variant["all_factors"]["ubi"], t["ubi"]),
            "glm_tier": fairness.migration(tier_by_variant["all_factors"]["glm"], t["glm"]),
            "total_risk_tier": fairness.migration(tier_by_variant["all_factors"]["total"],
                                                  t["total"])}
        for v, t in tier_by_variant.items() if v != "all_factors"}
    tele_only = [c for c in gbm_feats if c not in C.TRADITIONAL]
    no_contested = F.traditional_without(C.CONTESTED) + tele_only
    fair["proxy"] = {
        "sex_auc_from_telematics": fairness.proxy_auc(tr, tele_only, tr["Insured.sex"] == "Male"),
        "sex_auc_from_all_other": fairness.proxy_auc(tr, no_contested,
                                                     tr["Insured.sex"] == "Male"),
        "credit_r2_from_telematics": fairness.proxy_r2(tr, tele_only, tr["Credit.score"]),
        "credit_r2_from_all_other": fairness.proxy_r2(tr, no_contested, tr["Credit.score"]),
    }
    res["fairness"] = _round(fair)
    dump({"variants": {v: t["telematics_glm"] for v, t in fair["ae_by_group"].items()
                       if v in ("all_factors", "no_sex_no_credit")}}, "chart9_ae_by_group")
    pd.concat([pd.DataFrame(rows).assign(variant=v, model=m)
               for v, t in fair["ae_by_group"].items() for m, rows in t.items()]).to_csv(
        TABLES / "ae_by_group.csv", index=False)
    dump({"tier_edges": list(edges), "tiers_test": res["tiers"]["test"],
          "credibility": res["tiers"]["credibility"],
          "programs": res["tiers"]["programs"], "fairness": res["fairness"]},
         "chart6_tiers_fairness")
    log("fairness done")

    # ---------------------------------------------------------------- headline
    chosen = metrics["gbm"]
    res["headline"] = _round({
        "gini_traditional": metrics["glm_traditional"]["gini"],
        "gini_chosen": chosen["gini"],
        "gini_traditional_gbm": metrics["gbm_traditional"]["gini"],
        # like for like: the same boosted model with and without driving data
        "gini_lift_from_telematics": lifts["gbm_vs_gbm_traditional"]["delta_gini"],
        "gini_lift_total": lifts["gbm_vs_glm_traditional"]["delta_gini"],
        "calibration_ae_test": chosen["ae"],
        "share_earning_discount": res["tiers"]["programs"]["surcharge_and_discount"][
            "share_discounted"],
    })
    with open(C.REPORTS / "results.json", "w") as f:
        json.dump(res, f, indent=1, default=_json_default)
    log("wrote reports/results.json")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip CV tuning, fewer bootstraps")
    ap.add_argument("--n-boot", type=int, help="bootstrap draws (default 1,000; 100 if fast)")
    main(**vars(ap.parse_args()))
