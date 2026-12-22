"""Feature engineering shared by the GLMs and the GBM.

Design choices:
* Exposure enters every frequency model as an offset, never as a feature.
* ``AMT_Claim`` is never a frequency feature.
* Mileage is annualized (``Total.miles.driven`` covers the observed period only, so raw
  totals would partly re-encode exposure).
* Days driven are a share of the days insured, for the same reason (``DAYS_SHARE``).
* Event and turn rates are per 1,000 miles. Very low-mileage drivers produce extreme rates
  (up to 621 per 1,000 miles from a handful of events), so rates are capped at train-set
  percentiles before modelling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

ANNUAL_MILES = "tm_annual_miles"
# Annual.pct.driven is days driven / 365 whatever the time on risk, so a six-month driver tops
# out near 0.5. Models use days driven / days insured instead.
DAYS_SHARE = "tm_days_driven_share"
MILEAGE_BAND = "trad_mileage_band"
TERM = "policy_term"
# Claims in this dataset scale with exposure^1.87, not exposure^1: six-month policies claim
# at about 40% of the annual rate per year on risk. The Poisson offset alone would
# mis-price them, so policy term is also a rating variable. The data has no contract-term
# field, so it is read from days on risk: most policies sit exactly on a six-month or annual
# length, but "partial_year" is realized coverage (e.g. a cancellation), not known at quote.
# A filed plan would use the contracted term.
TERM_EDGES = (190, 360)  # days: <=190 half-year term, 191-360 partial year, >360 annual
# Self-reported annual mileage arrives pre-banded (10k / 15k / 20k km and so on), so the GLM
# rates it as bands, as a filed plan would. Upper edges in miles.
MILEAGE_BAND_EDGES = [5_000, 7_500, 10_000, 12_500]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Columns derived row by row (no fitted state)."""
    out = df.copy()
    out[ANNUAL_MILES] = out["Total.miles.driven"] / out["exposure"]
    out["tm_log_annual_miles"] = np.log1p(out[ANNUAL_MILES])
    out[DAYS_SHARE] = (out["Annual.pct.driven"] * 365 / out[C.DURATION]).clip(upper=1.0)
    # Harsh events per 1,000 miles: the two most-used thresholds plus a severe composite.
    out["tm_harsh_brake"] = out["Brake.08miles"]
    out["tm_harsh_accel"] = out["Accel.08miles"]
    out["tm_severe_events"] = out[[f"{k}.{lv}miles" for k in ("Accel", "Brake")
                                   for lv in ("11", "12", "14")]].sum(axis=1)
    out["tm_rush_share"] = out["Pct.drive.rush am"] + out["Pct.drive.rush pm"]
    out["tm_long_trip_share"] = out["Pct.drive.2hrs"]
    out["Car.age"] = out["Car.age"].clip(lower=0)  # -1/-2 are next-model-year vehicles
    out[TERM] = np.select(
        [out[C.DURATION] <= TERM_EDGES[0], out[C.DURATION] <= TERM_EDGES[1]],
        ["half_year", "partial_year"], "annual",
    )
    edges = [-np.inf, *MILEAGE_BAND_EDGES, np.inf]
    labels = [f"m{i}" for i in range(len(edges) - 1)]
    out[MILEAGE_BAND] = pd.cut(out["Annual.miles.drive"], edges, labels=labels).astype(str)
    return out


@dataclass
class Capper:
    """Caps heavy-tailed columns at a train-set quantile."""

    columns: list[str]
    q: float = 0.99
    limits_: dict[str, float] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> Capper:
        self.limits_ = {c: float(df[c].quantile(self.q)) for c in self.columns}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c, hi in self.limits_.items():
            out[c] = out[c].clip(upper=hi)
        return out


HEAVY_TAILED = (
    [ANNUAL_MILES, "tm_harsh_brake", "tm_harsh_accel", "tm_severe_events"]
    + [f"Accel.{lv}miles" for lv in C.EVENT_LEVELS]
    + [f"Brake.{lv}miles" for lv in C.EVENT_LEVELS]
    + [f"Left.turn.intensity{lv}" for lv in C.TURN_LEVELS]
    + [f"Right.turn.intensity{lv}" for lv in C.TURN_LEVELS]
    + ["Annual.miles.drive"]
)


class FeaturePipeline:
    """Derived columns, train-fitted caps and sparse-territory pooling. Fit on train only.

    Territories with fewer than ``min_territory`` training policies are folded into the base
    (most populous) territory. One territory holds 52 policies and no claims; left as its own
    level, its GLM coefficient runs toward minus infinity and destabilizes the whole fit.
    """

    def __init__(self, q: float = 0.99, min_territory: int = 300):
        self.capper = Capper(HEAVY_TAILED, q=q)
        self.min_territory = min_territory
        self.territories_: set[str] = set()
        self.base_territory_: str = ""

    def fit(self, df: pd.DataFrame) -> FeaturePipeline:
        self.capper.fit(add_derived(df))
        counts = df["Territory"].astype(str).value_counts()
        self.territories_ = set(counts[counts >= self.min_territory].index)
        self.base_territory_ = str(counts.index[0])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self.capper.transform(add_derived(df))
        out["tm_log_annual_miles"] = np.log1p(out[ANNUAL_MILES])
        for c in C.CATEGORICAL:
            out[c] = out[c].astype(str)
        out["Territory"] = out["Territory"].where(
            out["Territory"].isin(self.territories_), self.base_territory_
        )
        return out


def gbm_features(traditional: list[str], telematics: bool) -> list[str]:
    """Raw device fields, with the two that partly encode time on risk replaced: days driven by
    its share of days insured, total miles by its annualized version."""
    feats = list(traditional)
    if telematics:
        feats += [DAYS_SHARE if c == "Annual.pct.driven" else c
                  for c in C.TELEMATICS if c != "Total.miles.driven"] + [ANNUAL_MILES]
    return feats


# The curated telematics block the GLM uses, on the GBM's (untransformed) scale.
CURATED_TELEMATICS = [
    ANNUAL_MILES, DAYS_SHARE, "Avgdays.week", "Pct.drive.wkend", "tm_rush_share",
    "tm_long_trip_share", "tm_harsh_brake", "tm_harsh_accel", "tm_severe_events",
    "Left.turn.intensity10", "Right.turn.intensity10",
]


def traditional_without(excluded: list[str] | tuple[str, ...] = ()) -> list[str]:
    return [c for c in C.TRADITIONAL if c not in excluded]
