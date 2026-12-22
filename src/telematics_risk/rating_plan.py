"""The filed plan as data: rating tables, caps, tiers and filed factors in one JSON file.

The telematics GLM is additive on the log scale, so it can be written out exactly as a rating
manual would be: a base frequency, one curve per continuous factor and one table per categorical
factor. ``reports/filed_plan.json`` holds those tables with everything else needed to price a
driver from the raw device file. It is JSON rather than a pickle so it can be read factor by
factor, does not depend on a library version, and cannot run code when loaded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from . import tiers
from .models.glm import GLM, TELEMATICS_TERMS

PLAN_FILE = "filed_plan.json"
GRID_POINTS = 401
# factors the GLM uses on a log scale: interpolate their curves on that scale too
LOG_SCALE = {"tm_harsh_brake": 1.0, "tm_harsh_accel": 1.0, "tm_severe_events": 1.0,
             "Left.turn.intensity10": 1.0, "Right.turn.intensity10": 1.0,
             "tm_long_trip_share": 100.0}
CATEGORICAL = [c for c in C.CATEGORICAL if c != F.TERM]  # term is derived from Duration

SHARES = ["Annual.pct.driven", "Pct.drive.rush am", "Pct.drive.rush pm", "Pct.drive.2hrs",
          "Pct.drive.wkend"]
DEVICE_FIELDS = (["Total.miles.driven", *SHARES, "Avgdays.week"]
                 + [f"{k}.{lv}miles" for k in ("Accel", "Brake") for lv in ("08", "11", "12", "14")]
                 + ["Left.turn.intensity10", "Right.turn.intensity10"])
# every raw column the filed model reads; the other device fields are not needed
REQUIRED = [C.DURATION, *C.RAW_TRADITIONAL, *DEVICE_FIELDS]


def _space(x, scale: float | None):
    x = np.asarray(x, float)
    return x if scale is None else np.log1p(scale * x)


def _log_rel(glm: GLM, row: pd.DataFrame, column: str, values) -> np.ndarray:
    rows = pd.concat([row] * len(values), ignore_index=True)
    rows[column] = values
    ones = np.ones(len(values))
    return np.log(glm.predict(rows, ones)) - np.log(glm.predict(row, np.ones(1)))[0]


def rating_tables(glm: GLM, df: pd.DataFrame, n: int = GRID_POINTS) -> dict:
    """An additive frequency GLM as a base rate plus one table per factor. ``df`` supplies the
    categorical levels and the reference driver, whose relativity is 1 on every factor."""
    if glm.interactions:
        raise ValueError("a model with interactions cannot be written as one table per factor")
    row = df.iloc[[0]].copy()
    for k in glm.ranges_:
        row[k] = float(df[k].median())
    factors = []
    for k in glm.terms:
        block = "telematics" if k in TELEMATICS_TERMS else "traditional"
        if k in glm.ranges_:
            lo, hi = glm.ranges_[k]
            scale = LOG_SCALE.get(k)
            x = np.linspace(_space(lo, scale), _space(hi, scale), n)
            x = x if scale is None else np.expm1(x) / scale
            x[0], x[-1] = lo, hi
            factors.append({"column": k, "block": block, "log_scale": scale,
                            "x": [float(f"{v:.12g}") for v in x],
                            "log_rel": np.round(_log_rel(glm, row, k, x), 8).tolist()})
        else:
            col = F.MILEAGE_BAND if k == "Annual.miles.drive" else k
            levels = sorted(df[col].astype(str).unique())
            factors.append({"column": col, "block": block,
                            "levels": dict(zip(levels, _log_rel(glm, row, col, levels).tolist(),
                                               strict=True))})
    return {"base_log_frequency": float(np.log(glm.predict(row, np.ones(1)))[0]),
            "factors": factors}


@dataclass
class Scored:
    """One row per input driver. ``problem`` is empty for a priced driver."""

    table: pd.DataFrame
    features: pd.DataFrame  # model inputs of the priced drivers only


class FiledPlan:
    def __init__(self, spec: dict):
        self.spec = spec
        self.edges = tuple(spec["tier_edges"])
        self.pipe = F.FeaturePipeline()
        self.pipe.capper.limits_ = dict(spec["caps"])
        self.pipe.territories_ = set(spec["territories"])
        self.pipe.base_territory_ = spec["base_territory"]

    # ------------------------------------------------------------------ build, save, load
    @classmethod
    def build(cls, glm: GLM, train: pd.DataFrame, pipe: F.FeaturePipeline, sample: pd.DataFrame,
              sample_score, edges, programs: dict, meta: dict | None = None) -> FiledPlan:
        """``sample`` (prepared features) and its UBI scores set the constant that puts the
        tables' telematics product on the score's scale. The two differ only in their reference
        driver, so one ratio holds for everyone."""
        needed = {F.ANNUAL_MILES, "tm_harsh_brake", "tm_harsh_accel", "tm_severe_events",
                  *REQUIRED}
        plan = cls({
            "schema": 1, **(meta or {}), "required_columns": REQUIRED,
            "caps": {k: v for k, v in pipe.capper.limits_.items() if k in needed},
            "territories": sorted(pipe.territories_), "base_territory": pipe.base_territory_,
            "model": rating_tables(glm, train), "normalizer": 1.0,
            "tier_edges": [float(e) for e in edges],
            "programs": {k: {"factors": {str(t): round(float(f), 4)
                                         for t, f in p["factors"].items()},
                             "off_balance": float(p["off_balance"])}
                         for k, p in programs.items()}})
        plan.spec["normalizer"] = float(np.median(plan.ubi_score(sample)
                                                  / np.asarray(sample_score, float)))
        return plan

    def save(self, path: Path) -> Path:
        """Indented JSON with each list of numbers on one line, so the file reads as tables."""
        text = json.dumps(self.spec, indent=1)
        text = re.sub(r"\[\s+([-\d][^\[\]{}\"]*?)\s+\]",
                      lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text)
        Path(path).write_text(text + "\n", encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path: Path | None = None) -> FiledPlan:
        path = Path(path or C.REPORTS / PLAN_FILE)
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec.get("schema") != 1:
            raise ValueError(f"{path} is not a filed plan this version can read")
        return cls(spec)

    # ------------------------------------------------------------------ predict
    def block(self, X: pd.DataFrame, which: str) -> np.ndarray:
        """Sum of one block's log relativities for prepared features ``X``."""
        out = np.zeros(len(X))
        for f in self.spec["model"]["factors"]:
            if f["block"] != which:
                continue
            col = X[f["column"]]
            if "levels" in f:
                out += col.astype(str).map(f["levels"]).to_numpy(float)
            else:
                s = f["log_scale"]
                x = col.to_numpy(float).clip(f["x"][0], f["x"][-1])
                out += np.interp(_space(x, s), _space(f["x"], s), f["log_rel"])
        return out

    def frequency(self, X: pd.DataFrame) -> np.ndarray:
        """Expected claims per year on risk."""
        return np.exp(self.spec["model"]["base_log_frequency"] + self.block(X, "traditional")
                      + self.block(X, "telematics"))

    def ubi_score(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.block(X, "telematics")) / self.spec["normalizer"]

    def outside_range(self, X: pd.DataFrame) -> np.ndarray:
        """Per driver, how many inputs were clamped to the range the model was fitted on."""
        n = np.zeros(len(X), int)
        for f in self.spec["model"]["factors"]:
            if "levels" not in f:
                x = X[f["column"]].to_numpy(float)
                # the grid's end points are the fitted range; allow for rounding in the features
                tol = 1e-9 * max(1.0, abs(f["x"][-1]))
                n += (x < f["x"][0] - tol) | (x > f["x"][-1] + tol)
        return n

    # ------------------------------------------------------------------ raw driver file
    def problems(self, df: pd.DataFrame) -> pd.Series:
        """Why each row cannot be priced ('' if it can). A bad value is reported, never
        replaced: a guessed input is a wrong price."""
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {', '.join(missing)}")
        why = pd.Series([[] for _ in range(len(df))], index=df.index)

        def note(bad, text: str) -> None:
            for i in np.flatnonzero(np.asarray(bad)):
                why.iloc[i].append(text)

        numeric = [c for c in REQUIRED if c not in CATEGORICAL]
        num = df[numeric].apply(pd.to_numeric, errors="coerce")
        for c in numeric:
            v = num[c].to_numpy(float)
            bad = ~np.isfinite(v)
            note(bad, f"{c} is missing or not a number")
            ok = ~bad
            if c == C.DURATION:
                note(ok & (v <= 0), f"{c} must be above 0 days")
                note(ok & (v > 366), f"{c} is over 366 days: score one policy year at a time")
            elif c in SHARES:
                note(ok & ((v < -1e-9) | (v > 1 + 1e-9)), f"{c} must be between 0 and 1")
            elif c == "Avgdays.week":
                note(ok & ((v < 0) | (v > 7)), f"{c} must be between 0 and 7")
            elif c == "Car.age":  # -1 and -2 are next-model-year cars
                note(ok & (v < -2), f"{c} is below -2")
            else:
                note(ok & (v < 0), f"{c} is negative")
        levels = {f["column"]: f["levels"] for f in self.spec["model"]["factors"]
                  if "levels" in f}
        for c in CATEGORICAL:
            blank = df[c].isna().to_numpy()
            note(blank, f"{c} is missing")
            if c == "Territory":  # an unseen territory rates as the base one, as in the filing
                inf = [isinstance(t, float) and np.isinf(t) for t in df[c]]
                note(inf, f"{c} is not a code")
            else:
                note(~blank & ~df[c].astype(str).isin(levels[c]).to_numpy(),
                     f"{c} is not one of {', '.join(levels[c])}")
        return why.map("; ".join)

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df[[c for c in df.columns if c != "exposure"]].copy()
        for c in REQUIRED:
            if c not in CATEGORICAL:
                d[c] = d[c].astype(float)
        d["Territory"] = [str(int(t)) if isinstance(t, float) and t == int(t) else str(t)
                          for t in d["Territory"]]
        d["exposure"] = d[C.DURATION] / C.DAYS_PER_YEAR
        return self.pipe.transform(d)

    def score(self, df: pd.DataFrame, program: str = "surcharge_and_discount") -> Scored:
        if program not in self.spec["programs"]:
            raise ValueError(f"unknown program {program!r}: "
                             f"choose from {', '.join(self.spec['programs'])}")
        p = self.spec["programs"][program]
        labels, df = df.index, df.reset_index(drop=True)  # labels may repeat; rows are joined below
        out = pd.DataFrame(index=df.index)
        out["policy_id"] = df["policy_id"] if "policy_id" in df else np.arange(1, len(df) + 1)
        why = self.problems(df)
        ok = (why == "").to_numpy()
        X = self.prepare(df[ok])
        s = self.ubi_score(X)
        tier = tiers.assign(s, self.edges)
        factor = np.array([p["factors"][str(t)] for t in tier], float)
        priced = pd.DataFrame({
            "ubi_score": s, "tier": tier, "filed_factor": factor,
            "factor_after_off_balance": factor * p["off_balance"],
            "expected_claims": self.frequency(X) * X["exposure"].to_numpy(),
            "inputs_outside_fitted_range": self.outside_range(X)}, index=X.index)
        out = out.join(priced)
        for c in ("tier", "inputs_outside_fitted_range"):
            out[c] = out[c].astype("Int64")
        out["problem"] = why
        out.index, X.index = labels, labels[ok]
        return Scored(out, X)
