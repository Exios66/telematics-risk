"""Check a period of scored drivers against the filed plan: calibration, ranking, drift, tiers.

``python -m telematics_risk.monitor period.csv [--previous last_period.csv] [--out review.csv]``

``period.csv`` has the columns ``telematics_risk.score`` needs plus ``NB_Claim``. With
``--previous``, drivers in both files (matched on ``policy_id``) are checked for tier changes.
Exit codes: 0 nothing to review, 1 at least one check needs review, 2 the files could not be used.

A fixed band on actual-to-expected sends small cells to review by luck alone. Here a cell needs
review only if it is outside the band *and* its exact Poisson interval, adjusted for the number of
cells looked at, excludes 1. A cell outside the band without the evidence is reported as "too few
claims", which is not a pass.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import config as C
from . import evaluate as E
from . import fairness
from .data import read_csv_exact
from .glm_score import INPUTS
from .labels import feature_label
from .rating_plan import FiledPlan

# "no alert" rather than "ok": a small cell inside the band has not been shown to be right
OK, REVIEW, FEW = "no alert", "review", "too few claims"
DRIFT_INPUTS = [i.display for i in INPUTS]


# ---------------------------------------------------------------------------- drift
def psi_bins(x: np.ndarray, k: int = 10) -> dict:
    """Baseline decile edges and shares; repeated edges (many zeros) merge into one bin."""
    x = np.asarray(x, float)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]))
    count = np.bincount(np.searchsorted(edges, x, side="left"), minlength=len(edges) + 1)
    edges = edges[count[:-1] > 0]  # drop an empty bin by merging it into the next one up
    if count[-1] == 0:
        edges = edges[:-1]
    share = np.bincount(np.searchsorted(edges, x, side="left"), minlength=len(edges) + 1) / len(x)
    return {"edges": edges.tolist(), "share": share.tolist(), "n": len(x)}


def psi(base: dict, x: np.ndarray) -> tuple[float, float]:
    """Population stability index and the 99th percentile chance alone would give at these sample
    sizes: without drift, PSI / (1/n + 1/m) is about chi-squared with (bins - 1) df."""
    x = np.asarray(x, float)
    p = np.asarray(base["share"])
    q = np.bincount(np.searchsorted(base["edges"], x, side="left"), minlength=len(p))
    q = np.maximum(q, 0.5) / len(x)  # an empty bin counts as half a driver, not infinite drift
    noise = chi2.ppf(0.99, max(len(p) - 1, 1)) * (1 / base["n"] + 1 / len(x))
    return float(np.sum((q - p) * np.log(q / p))), float(noise)


def baseline(X: pd.DataFrame, tier, y, mu, w) -> dict:
    """What later periods are compared with, from the sample that set the tiers."""
    g, lo, hi = E.bootstrap(E.gini, tuple(np.asarray(a, float) for a in (y, mu, w)), seed=C.SEED)
    return {"drivers": len(X), "gini": g, "gini_se": round((hi - lo) / 3.92, 4),
            "tier_share": {str(t): float(np.mean(np.asarray(tier) == t)) for t in range(1, 6)},
            "inputs": {c: psi_bins(X[c]) for c in DRIFT_INPUTS}}


# ---------------------------------------------------------------------------- the review
def cells(X: pd.DataFrame, tier) -> dict[str, np.ndarray]:
    return {"Tier": np.array([f"Tier {t}" for t in tier], object), **fairness.groups(X)}


def ae_status(ae, lo, hi) -> str:
    """``lo``/``hi``: the interval already adjusted for the number of cells."""
    a, b = C.MONITORING["ae_band"]
    if a <= ae <= b:
        return OK
    return REVIEW if lo > 1 or hi < 1 else FEW


def _row(check, cell, value, lo, hi, limit, status, claims=np.nan) -> dict:
    return {"check": check, "cell": cell, "value": value, "lo": lo, "hi": hi, "claims": claims,
            "limit": limit, "status": status}


def review(base: dict, X: pd.DataFrame, tier, y, mu, w, previous: pd.Series | None = None,
           current: pd.Series | None = None, n_boot: int = 500) -> pd.DataFrame:
    """One row per check. ``previous`` and ``current`` are tiers indexed by policy id."""
    y, mu, w = (np.asarray(a, float) for a in (y, mu, w))
    M = C.MONITORING
    band = f"{M['ae_band'][0]:.2f} to {M['ae_band'][1]:.2f}"
    rows = [_row("Actual-to-expected", "Whole book", *(float(v) for v in E.ae_interval(
        y.sum(), mu.sum())), band, "", y.sum())]
    rows[0]["status"] = ae_status(*(rows[0][k] for k in ("value", "lo", "hi")))
    rows += [_row("Actual-to-expected", f"{r['attribute']}: {r['group']}"
                  if r["attribute"] != "Tier" else r["group"], r["ae"], r["family_lo"],
                  r["family_hi"], band, ae_status(r["ae"], r["family_lo"], r["family_hi"]),
                  r["claims"])
             for r in fairness.ae_table(y, mu, cells(X, tier))]
    try:
        g, lo, hi = E.bootstrap(E.gini, (y, mu, w), n=n_boot, seed=C.SEED)
    except ValueError:  # no claims in the period, or in a resample of it: nothing to rank
        rows.append(_row("Gini", "Whole book", np.nan, np.nan, np.nan, "", FEW, y.sum()))
    else:
        drop = base["gini"] - g
        # both Ginis are estimates, so the drop has to beat the noise in the two together
        noise = 1.96 * np.hypot((hi - lo) / 3.92, base["gini_se"])
        status = OK if drop <= M["gini_drop_alert"] else (REVIEW if drop > noise else FEW)
        rows.append(_row("Gini", "Whole book", g, lo, hi,
                         f"{base['gini'] - M['gini_drop_alert']:.3f} or more", status, y.sum()))
    for c in DRIFT_INPUTS:
        v, noise = psi(base["inputs"][c], X[c])
        rows.append(_row("Input drift (PSI)", feature_label(c), v, np.nan, np.nan,
                         f"{max(M['psi_alert'], noise):.2f} or less",
                         REVIEW if v > max(M["psi_alert"], noise) else OK))
    if previous is not None:
        both = pd.concat([previous.rename("a"), current.rename("b")], axis=1, join="inner").dropna()
        if both.empty:
            raise ValueError("no driver appears in both periods (matched on policy_id)")
        moved = float((both.a != both.b).mean())
        rows.append(_row("Tier migration", f"{len(both):,} drivers in both periods", moved, np.nan,
                         np.nan, f"{M['tier_migration_alert']:.0%} or less",
                         REVIEW if moved > M["tier_migration_alert"] else OK))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- how good is the rule
def _simulated_ae(mu, member: np.ndarray, rate: np.ndarray, n: int, rng) -> np.ndarray:
    """(n, cells) claim counts by cell when each driver claims at ``rate`` x expected."""
    out = np.empty((n, member.shape[1]))
    lam = np.asarray(mu, float) * rate
    for i in range(n):
        out[i] = rng.poisson(lam) @ member
    return out


def rule_performance(X: pd.DataFrame, tier, mu, n: int = 2000, seed: int = C.SEED) -> dict:
    """Simulated error rates of the A/E rule on a book like this one, against a fixed band.

    ``false_alarm``: share of reviews with at least one cell sent to review when the model is
    exactly right. ``power``: share that catch a tier whose true frequency is off by a factor."""
    rng = np.random.default_rng(seed)
    g = cells(X, tier)
    names, member = [], []
    for attr, v in g.items():
        for name in fairness.group_order(attr, v):
            names.append(f"{attr}: {name}")
            member.append(v == name)
    member = np.array(member, float).T
    expected = np.asarray(mu, float) @ member
    lo_band, hi_band = C.MONITORING["ae_band"]

    def flags(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ae, lo, hi = E.ae_interval(k, expected, 0.05 / len(expected))
        out = (ae < lo_band) | (ae > hi_band)
        return out, out & ((lo > 1) | (hi < 1))

    fixed, rule = flags(_simulated_ae(mu, member, np.ones(len(X)), n, rng))
    power = {}
    for t in range(1, 6):
        j = names.index(f"Tier: Tier {t}") if f"Tier: Tier {t}" in names else None
        if j is None:
            continue
        power[str(t)] = {"expected_claims": float(expected[j])}
        for shift in (1.25, 1.5, 2.0):
            # only this cell's count matters, and it is Poisson with a known mean
            k = rng.poisson(expected[j] * shift, 20_000).astype(float)
            ae, lo, _ = E.ae_interval(k, expected[j], 0.05 / len(expected))
            power[str(t)][f"{shift:g}"] = float(np.mean((ae > hi_band) & (lo > 1)))
    return {"drivers": len(X), "cells": len(expected), "simulations": n,
            "false_alarm_fixed_band": float(fixed.any(axis=1).mean()),
            "false_alarm_rule": float(rule.any(axis=1).mean()),
            "mean_cells_flagged_fixed_band": float(fixed.sum(axis=1).mean()), "power": power}


# ---------------------------------------------------------------------------- command line
def _period(plan: FiledPlan, path: Path, need_claims: bool):
    df = read_csv_exact(path)
    if need_claims and C.CLAIM_COUNT not in df:
        raise ValueError(f"missing column: {C.CLAIM_COUNT}")
    if df.empty:
        raise ValueError("no drivers in the file")
    s = plan.score(df)
    bad = s.table.problem != ""
    if bad.any():
        raise ValueError(f"{int(bad.sum()):,} rows cannot be scored, first: row "
                         f"{int(np.flatnonzero(bad)[0]) + 2}, {s.table.problem[bad].iloc[0]}. "
                         "Fix them before a review, or its totals would be partial")
    if need_claims:
        y = pd.to_numeric(df[C.CLAIM_COUNT], errors="coerce")
        if not (np.isfinite(y) & (y >= 0) & (y % 1 == 0)).all():
            raise ValueError(f"{C.CLAIM_COUNT} must be a whole number of 0 or more on every row")
        df[C.CLAIM_COUNT] = y
    return df, s


def _by_policy(df: pd.DataFrame, table: pd.DataFrame, path: Path) -> pd.Series:
    if "policy_id" not in df:
        raise ValueError(f"{path} needs a policy_id column to match drivers between periods")
    if df.policy_id.isna().any():
        raise ValueError(f"{path} has rows missing a policy_id")
    if df.policy_id.duplicated().any():
        raise ValueError(f"{path} repeats a policy_id")
    return table.set_index("policy_id").tier


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m telematics_risk.monitor",
                                 description="Check a period against the filed plan.")
    ap.add_argument("period", type=Path, help="CSV of drivers with NB_Claim")
    ap.add_argument("--previous", type=Path, help="last period's drivers, for tier migration")
    ap.add_argument("--plan", type=Path, help="filed plan (default: reports/filed_plan.json)")
    ap.add_argument("--out", type=Path, help="also write the checks to this CSV")
    a = ap.parse_args(argv)
    try:
        plan = FiledPlan.load(a.plan)
        if "monitoring_baseline" not in plan.spec:
            raise ValueError("the filed plan has no monitoring baseline")
        df, s = _period(plan, a.period, need_claims=True)
        prev = cur = None
        if a.previous:
            pdf, ps = _period(plan, a.previous, need_claims=False)
            prev, cur = _by_policy(pdf, ps.table, a.previous), _by_policy(df, s.table, a.period)
        if a.out and a.out.resolve() in {p.resolve() for p in (a.period, a.previous) if p}:
            raise ValueError("--out would overwrite an input file")
        r = review(plan.spec["monitoring_baseline"], s.features, s.table.tier.to_numpy(int),
                   df[C.CLAIM_COUNT], s.table.expected_claims.to_numpy(float),
                   s.features["exposure"], prev, cur)
        if a.out:
            r.to_csv(a.out, index=False)
    except (OSError, ValueError) as e:
        print(f"cannot review {a.period}: {e}", file=sys.stderr)
        return 2
    print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}", na_rep=""))
    n = int((r.status == REVIEW).sum())
    few = int((r.status == FEW).sum())
    print(f"\n{n} to review, {few} with too few claims to tell, {len(r) - n - few} with no alert")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
