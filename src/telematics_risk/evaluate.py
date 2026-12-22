"""Pricing-model evaluation: deviance, ordered Lorenz / Gini, lift, double lift, A/E.

Conventions: ``y`` is the observed claim count, ``mu`` the predicted claim count
(predicted frequency x exposure) and ``w`` the exposure in years. Rankings use predicted
*frequency* (mu / w), so a driver is not ranked riskier just for being on risk longer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Mean unit Poisson deviance (lower is better)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    return float(np.mean(2.0 * (term - (y - mu))))


def gamma_deviance(y: np.ndarray, mu: np.ndarray, weight: np.ndarray | None = None) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    w = np.ones_like(y) if weight is None else np.asarray(weight, float)
    d = 2.0 * (-np.log(y / mu) + (y - mu) / mu)
    return float(np.sum(w * d) / np.sum(w))


def lorenz_curve(y, mu, w) -> tuple[np.ndarray, np.ndarray]:
    """Ordered Lorenz curve: cumulative exposure share vs. cumulative claim share,
    policies sorted from lowest to highest predicted frequency. Tied predictions form one
    straight segment, so the result never depends on row order."""
    y, mu, w = (np.asarray(a, float) for a in (y, mu, w))
    if not y.sum() > 0:
        raise ValueError("lorenz_curve is undefined with no claims (sum of y <= 0)")
    score = mu / w
    order = np.argsort(score, kind="mergesort")
    s, cw, cy = score[order], np.cumsum(w[order]), np.cumsum(y[order])
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    x = np.concatenate([[0.0], cw[last_of_tie] / w.sum()])
    c = np.concatenate([[0.0], cy[last_of_tie] / y.sum()])
    return x, c


def gini(y, mu, w) -> float:
    """Gini index of the ordered Lorenz curve (Frees, Meyers & Cummings 2011).
    0 = no better than random; higher = better risk segmentation."""
    x, c = lorenz_curve(y, mu, w)
    return float(1.0 - 2.0 * np.trapezoid(c, x))


def normalized_gini(y, mu, w) -> float:
    """Gini divided by the Gini of an oracle that ranks on observed frequency."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    oracle = gini(y, y + 1e-9 * w, w)
    if not oracle > 0:
        raise ValueError("oracle Gini is not positive (no claims or no segmentation possible)")
    return gini(y, mu, w) / oracle


def bootstrap(
    stat, arrays: tuple[np.ndarray, ...], n: int = 500, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Point estimate and percentile interval of ``stat(*arrays)``."""
    arrays = tuple(np.asarray(a) for a in arrays)
    rng = np.random.default_rng(seed)
    m = len(arrays[0])
    draws = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        draws[i] = stat(*(a[idx] for a in arrays))
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(stat(*arrays)), float(lo), float(hi)


def _exposure_bins(score: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """Assign bins 1..k holding (roughly) equal exposure, ordered by score."""
    order = np.argsort(score, kind="mergesort")
    cum = np.cumsum(w[order]) / w.sum()
    bins = np.empty(len(score), int)
    bins[order] = np.minimum((cum * k - 1e-12).astype(int), k - 1) + 1
    return bins


def garwood_interval(claims, exposure, alpha: float = 0.05):
    """Exact Poisson (Garwood) interval for claims / exposure: (lower, upper) frequencies.
    The lower bound is exactly 0 when there are no claims."""
    k = np.asarray(claims, float)
    e = np.asarray(exposure, float)
    lo = np.where(k > 0, chi2.ppf(alpha / 2, 2 * np.maximum(k, 1)) / 2, 0.0) / e
    hi = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2 / e
    return lo, hi


def ae_interval(claims, expected, alpha: float = 0.05):
    """Actual-to-expected with its exact Poisson interval: (ratio, lower, upper). Expected claims
    are taken as given, so model error is not in the interval."""
    lo, hi = garwood_interval(claims, expected, alpha)
    return np.asarray(claims, float) / np.asarray(expected, float), lo, hi


def lift_table(y, mu, w, k: int = 10) -> pd.DataFrame:
    """Actual vs. expected frequency by predicted-frequency decile (equal exposure)."""
    y, mu, w = (np.asarray(a, float) for a in (y, mu, w))
    b = _exposure_bins(mu / w, w, k)
    t = (
        pd.DataFrame({"bin": b, "y": y, "mu": mu, "w": w})
        .groupby("bin")
        .agg(policies=("y", "size"), exposure=("w", "sum"), claims=("y", "sum"),
             expected=("mu", "sum"))
    )
    t["actual_freq"] = t.claims / t.exposure
    t["expected_freq"] = t.expected / t.exposure
    t["ae"] = t.claims / t.expected
    t["actual_freq_lo"], t["actual_freq_hi"] = garwood_interval(t.claims, t.exposure)
    return t.reset_index()


def actual_to_expected(y, mu) -> float:
    return float(np.sum(y) / np.sum(mu))


def double_lift(y, mu_a, mu_b, w, k: int = 10) -> pd.DataFrame:
    """Sort by the ratio of model A to model B; in each bin compare both models' average
    prediction with the actual, all relative to the overall actual frequency. Whichever
    model tracks the actual line across the bins is the better one where they disagree."""
    y, mu_a, mu_b, w = (np.asarray(a, float) for a in (y, mu_a, mu_b, w))
    b = _exposure_bins(mu_a / mu_b, w, k)
    t = (
        pd.DataFrame({"bin": b, "y": y, "a": mu_a, "b": mu_b, "w": w})
        .groupby("bin").agg(exposure=("w", "sum"), y=("y", "sum"), a=("a", "sum"), b=("b", "sum"))
    )
    overall = y.sum() / w.sum()
    t["actual_rel"] = t.y / t.exposure / overall
    t["model_a_rel"] = t.a / t.exposure / overall
    t["model_b_rel"] = t.b / t.exposure / overall
    return t.reset_index()[["bin", "exposure", "actual_rel", "model_a_rel", "model_b_rel"]]


def summarize(y, mu, w, n_boot: int = 500, seed: int = 0) -> dict[str, float]:
    g, glo, ghi = bootstrap(gini, (y, mu, w), n=n_boot, seed=seed)
    return {
        "poisson_deviance": poisson_deviance(y, mu),
        "gini": g,
        "gini_lo": glo,
        "gini_hi": ghi,
        "normalized_gini": normalized_gini(y, mu, w),
        "ae": actual_to_expected(y, mu),
        "auc_any_claim": auc_any_claim(y, mu, w),
    }


def auc_any_claim(y, mu, w) -> float:
    """Secondary metric only: AUC of predicted frequency for 'filed at least one claim'."""
    from sklearn.metrics import roc_auc_score

    y, mu, w = (np.asarray(a, float) for a in (y, mu, w))
    return float(roc_auc_score(y > 0, mu / w))


def gini_lift(y, mu_new, mu_base, w, n_boot: int = 500,
              seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap of Gini(new) - Gini(base) on the same resampled policies."""
    return bootstrap(
        lambda yy, a, b, ww: gini(yy, a, ww) - gini(yy, b, ww),
        (y, mu_new, mu_base, w), n=n_boot, seed=seed,
    )
