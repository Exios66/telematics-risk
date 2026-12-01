"""Credibility for UBI tier factors.

A tier's indicated factor is its claim experience relative to the traditional plan. With a few
hundred claims per tier, that experience is noisy, so the filed factor blends it with a
complement of credibility.

**Complement: the model's predicted tier factor.** A new UBI program has a model before it has
experience; credibility decides how far the tier's experience may pull away from it. To be
consistent with that complement, the quantity credibility-weighted is each tier's experience
*relative to the model* (actual over model-expected claims), so the between-tier variance
measures how much tiers really depart from the model. Measuring it around the book mean instead
would credit the model's own ranking as "tier signal" and push every Z to about 1.

Bühlmann-Straub is estimated nonparametrically from driver-level data. Limited-fluctuation
credibility against a complement of 1.0 (no tier effect) is reported as a conservative
sensitivity, not filed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

FULL_CREDIBILITY_CLAIMS = 1082  # 90% probability of being within 5% of the expected count


@dataclass(frozen=True)
class BuhlmannStraub:
    epv: float  # expected process variance
    vhm: float  # variance of hypothetical means (floored at 0)
    k: float  # EPV / VHM; inf when VHM is 0
    z: dict[int, float]  # credibility per tier


def buhlmann_straub(tier: np.ndarray, y: np.ndarray, mu_model: np.ndarray) -> BuhlmannStraub:
    """Nonparametric Bühlmann-Straub on X_ij = y_ij / mu_ij with weights m_ij = mu_ij."""
    d = pd.DataFrame({"tier": np.asarray(tier), "y": np.asarray(y, float),
                      "m": np.asarray(mu_model, float)})
    d["x"] = d.y / d.m
    g = d.groupby("tier")
    m_i = g.m.sum()
    xbar_i = g.y.sum() / m_i  # weighted mean of x within tier = claims / expected
    n_i = g.size()
    m, xbar, r = m_i.sum(), d.y.sum() / m_i.sum(), len(m_i)
    dev = d.m * (d.x - d.tier.map(xbar_i)) ** 2
    epv = float(dev.sum() / (n_i - 1).sum())
    denom = m - np.sum(m_i**2) / m  # 0 when only one tier is occupied
    vhm = float((np.sum(m_i * (xbar_i - xbar) ** 2) - (r - 1) * epv) / denom) if denom > 0 else 0.0
    vhm = max(vhm, 0.0)
    k = epv / vhm if vhm > 0 else math.inf
    z = {int(t): (float(mt / (mt + k)) if vhm > 0 else 0.0) for t, mt in m_i.items()}
    return BuhlmannStraub(epv=epv, vhm=vhm, k=k, z=z)


def limited_fluctuation_z(claims: np.ndarray,
                          standard: int = FULL_CREDIBILITY_CLAIMS) -> np.ndarray:
    return np.minimum(1.0, np.sqrt(np.asarray(claims, float) / standard))


def add_credibility(table: pd.DataFrame, bs: BuhlmannStraub) -> pd.DataFrame:
    """Add Bühlmann-Straub and limited-fluctuation factors to a ``tiers.tier_table`` frame."""
    out = table.copy()
    out["Z_bs"] = out.tier.map(bs.z).astype(float)
    out["credible_factor"] = (out.Z_bs * out.indicated_factor
                              + (1 - out.Z_bs) * out.predicted_factor)
    out["Z_lf"] = limited_fluctuation_z(out.claims.to_numpy())
    out["lf_factor"] = out.Z_lf * out.indicated_factor + (1 - out.Z_lf) * 1.0
    return out
