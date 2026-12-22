"""Poisson frequency and Gamma severity GLMs (statsmodels, log link).

Continuous effects use B-splines (patsy ``bs``); categorical factors are dummy coded.
Spline inputs are clipped to the training range at prediction time so that splines never
extrapolate, the same guard a filed rating plan gets from capped rating tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def safe(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


# term templates per variable: "{v}" is replaced by the safe column name
TRADITIONAL_TERMS = {
    "Insured.age": "bs({v}, df=4)",
    "Insured.sex": "C({v})",
    "Car.age": "bs({v}, df=3)",
    "Marital": "C({v})",
    "Car.use": "C({v})",
    "Credit.score": "bs({v}, df=3)",
    "Region": "C({v})",
    "Annual.miles.drive": "C(trad_mileage_band)",  # banded in features.py
    "Years.noclaims": "bs({v}, df=3)",
    "Territory": "C({v})",
    "policy_term": "C({v})",
}

# A compact, interpretable telematics block: mileage, usage pattern and driving behaviour.
TELEMATICS_TERMS = {
    "tm_log_annual_miles": "bs({v}, df=4)",
    "tm_days_driven_share": "bs({v}, df=3)",
    "Avgdays.week": "bs({v}, df=3)",
    "Pct.drive.wkend": "bs({v}, df=3)",
    "tm_rush_share": "bs({v}, df=3)",
    "tm_long_trip_share": "np.log1p(100 * {v})",
    "tm_harsh_brake": "bs(np.log1p({v}), df=3)",
    "tm_harsh_accel": "bs(np.log1p({v}), df=3)",
    "tm_severe_events": "np.log1p({v})",
    "Left.turn.intensity10": "np.log1p({v})",
    "Right.turn.intensity10": "np.log1p({v})",
}


def spec(traditional: list[str], telematics: bool) -> dict[str, str]:
    terms = {k: TRADITIONAL_TERMS[k] for k in traditional}
    if telematics:
        terms.update(TELEMATICS_TERMS)
    return terms


@dataclass
class GLM:
    terms: dict[str, str]
    family: str = "poisson"  # or "gamma"
    interactions: list[str] = field(default_factory=list)  # extra raw patsy terms
    result_: object = None
    ranges_: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def formula_rhs(self) -> str:
        parts = [t.format(v=safe(k)) for k, t in self.terms.items()] + self.interactions
        return " + ".join(parts)

    def _frame(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for k, t in self.terms.items():
            if k == "Annual.miles.drive":
                out["trad_mileage_band"] = df["trad_mileage_band"]
                continue
            col = df[k]
            if not t.startswith("C("):
                col = col.astype(float)
                if fit:
                    self.ranges_[k] = (float(col.min()), float(col.max()))
                else:
                    col = col.clip(*self.ranges_[k])
            out[safe(k)] = col
        return out

    def fit(self, df: pd.DataFrame, y: np.ndarray, exposure: np.ndarray | None = None,
            weights: np.ndarray | None = None) -> GLM:
        data = self._frame(df, fit=True)
        data["_y"] = np.asarray(y, float)
        if self.family == "poisson":
            fam = sm.families.Poisson()
            offset = np.log(np.asarray(exposure, float))
            model = smf.glm(f"_y ~ {self.formula_rhs}", data, family=fam, offset=offset)
        else:
            fam = sm.families.Gamma(link=sm.families.links.Log())
            model = smf.glm(f"_y ~ {self.formula_rhs}", data, family=fam,
                            var_weights=None if weights is None else np.asarray(weights, float))
        self.result_ = model.fit()
        return self

    def predict(self, df: pd.DataFrame, exposure: np.ndarray | None = None) -> np.ndarray:
        """Expected claim count (Poisson, given exposure) or expected severity (Gamma)."""
        data = self._frame(df, fit=False)
        if self.family == "poisson":
            off = np.log(np.asarray(exposure, float)) if exposure is not None else np.zeros(len(df))
            return np.asarray(self.result_.predict(data, offset=off))
        return np.asarray(self.result_.predict(data))

    def relativity_curve(self, df: pd.DataFrame, var: str, grid: np.ndarray) -> pd.DataFrame:
        """exp(f(x) - f(median)) for one variable. With a log link and no interactions on
        ``var`` this does not depend on the other rating factors."""
        base = df.iloc[[0]].copy()
        rows = pd.concat([base] * len(grid), ignore_index=True)
        rows[var] = grid
        pred = self.predict(rows, np.ones(len(grid)) if self.family == "poisson" else None)
        ref_row = base.copy()
        ref_row[var] = float(df[var].median())
        ref = self.predict(ref_row, np.ones(1) if self.family == "poisson" else None)[0]
        return pd.DataFrame({"x": grid, "relativity": pred / ref})


def frequency_glm(traditional: list[str], telematics: bool, **kw) -> GLM:
    return GLM(spec(traditional, telematics), family="poisson", **kw)


def severity_glm(telematics: bool = False) -> GLM:
    """Severity on claimants (about 2,700 in train): a lean traditional plan, territory and
    term dropped as too thin to rate. ``telematics=True`` adds annualized mileage."""
    terms = {k: v for k, v in TRADITIONAL_TERMS.items() if k not in ("Territory", "policy_term")}
    terms["Insured.age"] = "bs({v}, df=3)"
    if telematics:
        terms["tm_log_annual_miles"] = "{v}"
    return GLM(terms, family="gamma")


__all__ = ["GLM", "frequency_glm", "severity_glm", "safe"]
