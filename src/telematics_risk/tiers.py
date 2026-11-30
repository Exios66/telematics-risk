"""From model score to UBI price: risk tiers, indicated factors, capped discount bands.

Tiers are cut on the *telematics relativity*: the telematics model's predicted frequency
divided by the traditional rating plan's, normalized to average 1.0. The traditional plan
already charges for age, territory, credit and so on, so a UBI factor cut on total predicted
risk would double-count those factors. The relativity isolates what the device adds.

Tier edges are the validation-set quintiles of the relativity (fixed cuts around 1.0 put 60%
of drivers in one tier, because the relativity is heavily skewed: most drivers sit well below
average and a minority far above it).

Each tier's indicated factor is a loss-ratio-style indication: actual claims over the
claims the traditional plan expects, relative to the same ratio for the whole book. Factors
are indicated on one sample (validation) and confirmed on another (test).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TIER_QUANTILES = (0.2, 0.4, 0.6, 0.8)
TIER_NAMES = ("Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5")  # 1 = lowest risk


def telematics_relativity(mu_full: np.ndarray, mu_trad: np.ndarray) -> np.ndarray:
    """Ratio of telematics to traditional prediction, rescaled to an average of 1.0."""
    mu_full, mu_trad = np.asarray(mu_full, float), np.asarray(mu_trad, float)
    return (mu_full / mu_trad) / (mu_full.sum() / mu_trad.sum())


def fit_edges(score: np.ndarray, quantiles: tuple[float, ...] = TIER_QUANTILES) -> tuple:
    return tuple(float(q) for q in np.quantile(np.asarray(score, float), quantiles))


def assign(score: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    """Tier number 1..len(edges)+1 (1 = lowest relativity)."""
    return np.searchsorted(np.asarray(edges), np.asarray(score, float), side="right") + 1


def tier_table(tier, y, mu_trad, mu_full, w, losses=None) -> pd.DataFrame:
    """Per-tier volume, observed frequency and indicated factor over the traditional plan."""
    d = pd.DataFrame({"tier": tier, "y": y, "trad": mu_trad, "full": mu_full, "w": w})
    if losses is not None:
        d["loss"] = losses
    agg = {"policies": ("y", "size"), "exposure": ("w", "sum"), "claims": ("y", "sum"),
           "trad_expected": ("trad", "sum"), "full_expected": ("full", "sum")}
    if losses is not None:
        agg["losses"] = ("loss", "sum")
    t = d.groupby("tier").agg(**agg).reindex(range(1, len(TIER_NAMES) + 1), fill_value=0)
    book_ae = d.y.sum() / d.trad.sum()
    t["share_drivers"] = t.policies / t.policies.sum()
    t["actual_freq"] = t.claims / t.exposure
    t["trad_freq"] = t.trad_expected / t.exposure
    t["indicated_factor"] = (t.claims / t.trad_expected) / book_ae
    t["predicted_factor"] = (t.full_expected / t.trad_expected) / (d.full.sum() / d.trad.sum())
    t.insert(0, "name", list(TIER_NAMES))
    return t.reset_index()


@dataclass(frozen=True)
class BandPolicy:
    """How indicated factors become filed UBI factors."""

    floor: float = 0.70  # maximum discount 30%
    cap: float = 1.25  # maximum surcharge 25%
    step: float = 0.05  # factors are filed in 5-point steps
    discount_only: bool = False

    def apply(self, indicated: np.ndarray) -> np.ndarray:
        hi = 1.0 if self.discount_only else self.cap
        # round first, then clip to the steps inside [floor, hi], so no filed factor breaks a bound
        lo_k = np.ceil(self.floor / self.step - 1e-9)
        hi_k = np.floor(hi / self.step + 1e-9)
        k = np.clip(np.round(np.asarray(indicated, float) / self.step), lo_k, hi_k)
        return k * self.step


def premium_effect(tier, factors: dict[int, float], base_premium, losses) -> dict[str, float]:
    """Effect of applying tier factors to a base premium.

    ``off_balance`` is the uniform base-rate change needed to keep premium neutral; a
    discount-only program needs one above 1.0 (everyone else pays for the discounts).
    """
    tier = np.asarray(tier)
    f = np.vectorize(factors.get)(tier).astype(float)
    base_premium, losses = np.asarray(base_premium, float), np.asarray(losses, float)
    prem = base_premium * f
    off_balance = float(base_premium.sum() / prem.sum())
    return {
        "premium_change": float(prem.sum() / base_premium.sum() - 1.0),
        "off_balance": off_balance,
        # what each tier pays relative to today once the base rate is off-balanced
        "effective_factors": {int(k): float(v) * off_balance for k, v in factors.items()},
        "share_discounted": float(np.mean(f < 1.0)),
        "share_surcharged": float(np.mean(f > 1.0)),
        "loss_ratio_spread_before": _lr_spread(tier, base_premium, losses),
        "loss_ratio_spread_after": _lr_spread(tier, prem * base_premium.sum() / prem.sum(),
                                              losses),
    }


def loss_ratio_by_tier(tier, premium, losses) -> pd.Series:
    d = pd.DataFrame({"tier": tier, "p": premium, "l": losses}).groupby("tier").sum()
    return d.l / d.p / (d.l.sum() / d.p.sum())


def _lr_spread(tier, premium, losses) -> float:
    """Max minus min relative loss ratio across tiers (0 = every tier priced equally well)."""
    r = loss_ratio_by_tier(tier, premium, losses)
    return float(r.max() - r.min())
