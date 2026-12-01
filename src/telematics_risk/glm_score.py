"""The filed model's UBI score: the telematics block of the telematics GLM.

The telematics GLM is additive on the log scale and has no interactions on its telematics
terms, so its telematics contribution for a driver is a product of 11 one-dimensional
relativities, one per input, each relative to the book median. That product, normalized so
the book averages 1.0 (weighted by traditional expected claims, like
``tiers.telematics_relativity``), is the score a filed plan would tier on.

Because it is a product of 1-D curves, the case-study page can reproduce it exactly (up to
linear interpolation) from per-input curves: :func:`curves` exports each input's log
relativity on a grid and :func:`interp_score` is the Python mirror of the page's JavaScript.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .labels import feature_label
from .models.glm import GLM


def _identity(x):
    return x


@dataclass(frozen=True)
class Input:
    column: str  # GLM input column
    display: str  # frame column shown on the slider
    unit: str
    group: str
    format: str  # "int", "pct" or "num"
    to_glm: Callable = _identity
    from_glm: Callable = _identity
    log_grid: bool = False  # space the curve's grid evenly in log1p(grid_scale * display)
    grid_scale: float = 1.0


INPUTS: list[Input] = [
    Input("tm_log_annual_miles", "tm_annual_miles", "mi/yr", "Mileage & usage", "int",
          np.log1p, np.expm1, log_grid=True),
    Input("Annual.pct.driven", "Annual.pct.driven", "of days", "Mileage & usage", "pct"),
    Input("Avgdays.week", "Avgdays.week", "days/wk", "Mileage & usage", "num"),
    Input("Pct.drive.wkend", "Pct.drive.wkend", "of driving", "Timing", "pct"),
    Input("tm_rush_share", "tm_rush_share", "of driving", "Timing", "pct"),
    # the GLM term is log1p(100 x), so the grid follows that scale
    Input("tm_long_trip_share", "tm_long_trip_share", "of time", "Timing", "pct",
          log_grid=True, grid_scale=100.0),
    Input("tm_harsh_brake", "tm_harsh_brake", "per 1,000 mi", "Behaviour", "num",
          log_grid=True),
    Input("tm_harsh_accel", "tm_harsh_accel", "per 1,000 mi", "Behaviour", "num",
          log_grid=True),
    Input("tm_severe_events", "tm_severe_events", "per 1,000 mi", "Behaviour", "num",
          log_grid=True),
    Input("Left.turn.intensity10", "Left.turn.intensity10", "per 1,000 mi", "Behaviour", "num",
          log_grid=True),
    Input("Right.turn.intensity10", "Right.turn.intensity10", "per 1,000 mi", "Behaviour",
          "num", log_grid=True),
]


def reference(df: pd.DataFrame) -> dict[str, float]:
    """Book median of each input, on the display scale (call with validation)."""
    return {i.display: float(df[i.display].median()) for i in INPUTS}


def _ref_row(df: pd.DataFrame, ref: dict[str, float]) -> pd.DataFrame:
    row = df.iloc[[0]].copy()
    for i in INPUTS:
        row[i.display] = ref[i.display]
        row[i.column] = i.to_glm(ref[i.display])
    return row


def _term(glm: GLM, row: pd.DataFrame, inp: Input, display_values: np.ndarray) -> np.ndarray:
    """log relativity of one input at ``display_values``, all else at the reference."""
    v = np.asarray(display_values, float)
    rows = pd.concat([row] * len(v), ignore_index=True)
    rows[inp.display] = v
    rows[inp.column] = inp.to_glm(v)
    log_ref = np.log(glm.predict(row, np.ones(1)))[0]
    return np.log(glm.predict(rows, np.ones(len(v)))) - log_ref


def block_log_relativities(glm: GLM, df: pd.DataFrame, ref: dict[str, float]) -> pd.DataFrame:
    """Per-input log relativity for each driver, relative to the book median."""
    row = _ref_row(df, ref)
    return pd.DataFrame({i.display: _term(glm, row, i, df[i.display].to_numpy())
                         for i in INPUTS}, index=df.index)


def normalizer(log_rel: pd.DataFrame, mu_trad: np.ndarray) -> float:
    """Constant that makes the score average 1.0, weighted by traditional expected claims."""
    mu_trad = np.asarray(mu_trad, float)
    return float(np.sum(mu_trad * np.exp(log_rel.sum(axis=1).to_numpy())) / np.sum(mu_trad))


def score(log_rel: pd.DataFrame, c: float) -> np.ndarray:
    return np.exp(log_rel.sum(axis=1).to_numpy()) / c


def _nice_step(span: float, positions: int = 100) -> float:
    raw = span / positions
    mag = 10 ** np.floor(np.log10(raw))
    return float(next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw))


def curves(glm: GLM, df: pd.DataFrame, ref: dict[str, float], n: int = 201) -> list[dict]:
    """Each input's relativity curve over the range the GLM clips it to."""
    row = _ref_row(df, ref)
    out = []
    for i in INPUTS:
        lo, hi = (float(i.from_glm(b)) for b in glm.ranges_[i.column])
        if i.log_grid:
            a = i.grid_scale
            x = np.expm1(np.linspace(np.log1p(a * lo), np.log1p(a * hi), n)) / a
        else:
            x = np.linspace(lo, hi, n)
        x[0], x[-1] = lo, hi
        out.append({"key": i.display, "label": feature_label(i.display), "unit": i.unit,
                    "group": i.group, "format": i.format, "min": lo, "max": hi,
                    "step": _nice_step(hi - lo), "median": ref[i.display],
                    "space": "log1p" if i.log_grid else "linear", "scale": i.grid_scale,
                    "x": x.tolist(), "log_rel": _term(glm, row, i, x).tolist()})
    return out


def interp_score(curves: list[dict], values: dict[str, float], c: float) -> float:
    """Python mirror of the page: clamp each value, interpolate its log relativity linearly
    in the curve's grid space (log1p or linear), sum, exponentiate, normalize."""
    total = 0.0
    for cv in curves:
        v = min(max(float(values[cv["key"]]), cv["min"]), cv["max"])
        a = cv["scale"]

        def f(z, a=a, log=cv["space"] == "log1p"):
            return np.log1p(a * np.asarray(z, float)) if log else np.asarray(z, float)

        total += float(np.interp(f(v), f(cv["x"]), cv["log_rel"]))
    return float(np.exp(total) / c)


def presets(df_te: pd.DataFrame, score_te: np.ndarray, tier_te: np.ndarray,
            ref: dict[str, float], curves: list[dict]) -> list[dict]:
    """One real test driver per tier (nearest the tier's median score), then the book median.
    Values are clamped to the slider ranges; no identifiers are kept."""
    rng = {cv["key"]: (cv["min"], cv["max"]) for cv in curves}

    def clamp(values: dict) -> dict:
        return {k: float(min(max(v, rng[k][0]), rng[k][1])) for k, v in values.items()}

    log_s, tier_te = np.log(np.asarray(score_te, float)), np.asarray(tier_te)
    out = []
    for t in range(1, 6):
        idx = np.flatnonzero(tier_te == t)
        j = idx[np.argmin(np.abs(log_s[idx] - np.median(log_s[idx])))]
        out.append({"name": f"Tier {t} driver", "tier": t,
                    "values": clamp({i.display: float(df_te[i.display].iloc[j])
                                     for i in INPUTS})})
    out.append({"name": "Book median", "tier": None, "values": clamp(dict(ref))})
    return out
