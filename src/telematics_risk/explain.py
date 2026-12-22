"""Explainability: SHAP for the GBM, partial dependence / ICE, and GLM relativities side by
side with GBM partial dependence, so the two models can be read as one story."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .models.gbm import PoissonGBM
from .models.glm import GLM

# GBM feature -> (GLM column it maps to, transform from the GBM scale to the GLM column)
GLM_EQUIVALENT = {
    "tm_annual_miles": ("tm_log_annual_miles", np.log1p),
    "Brake.08miles": ("tm_harsh_brake", lambda x: x),
    "Accel.08miles": ("tm_harsh_accel", lambda x: x),
    "tm_days_driven_share": ("tm_days_driven_share", lambda x: x),
    "Credit.score": ("Credit.score", lambda x: x),
    "Insured.age": ("Insured.age", lambda x: x),
    "Years.noclaims": ("Years.noclaims", lambda x: x),
    "Avgdays.week": ("Avgdays.week", lambda x: x),
    "Pct.drive.wkend": ("Pct.drive.wkend", lambda x: x),
}


def shap_importance(model: PoissonGBM, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, float]:
    sv, base = model.shap_values(df)
    imp = (
        pd.DataFrame({"feature": model.features, "mean_abs_shap": np.abs(sv).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp["share"] = imp.mean_abs_shap / imp.mean_abs_shap.sum()
    return imp, sv, base


def waterfall(model: PoissonGBM, sv_row: np.ndarray, base: float, x_row: pd.Series,
              top: int = 8) -> dict:
    """One driver's log-frequency build-up: base rate, top contributions, everything else."""
    order = np.argsort(-np.abs(sv_row))
    keep, rest = order[:top], order[top:]
    steps = [{"feature": model.features[i], "value": _fmt(x_row[model.features[i]]),
              "shap": float(sv_row[i])} for i in keep]
    steps.append({"feature": f"{len(rest)} other features", "value": "", "shap":
                  float(sv_row[rest].sum())})
    return {"base_log_freq": base, "base_freq": float(np.exp(base)),
            "pred_freq": float(np.exp(base + sv_row.sum())), "steps": steps}


def _fmt(v) -> str:
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer()):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"
    return str(v)


def partial_dependence(model: PoissonGBM, df: pd.DataFrame, feature: str, grid: np.ndarray,
                       n_ice: int = 40, seed: int = 0) -> dict:
    """PDP and ICE on the frequency scale, plus the PDP as a relativity to its median point."""
    rng = np.random.default_rng(seed)
    sample = df.iloc[rng.choice(len(df), size=min(600, len(df)), replace=False)]
    curves = np.empty((len(sample), len(grid)))
    for j, g in enumerate(grid):
        tmp = sample.copy()
        tmp[feature] = g
        curves[:, j] = model.predict(tmp)  # per-year frequency (exposure = 1)
    pdp = curves.mean(axis=0)
    ref = np.interp(float(df[feature].median()), grid, pdp)
    return {"grid": grid.tolist(), "pdp": pdp.tolist(), "relativity": (pdp / ref).tolist(),
            "ice": curves[:n_ice].tolist()}


def glm_relativity(glm: GLM, df: pd.DataFrame, gbm_feature: str, grid: np.ndarray) -> list[float]:
    col, fn = GLM_EQUIVALENT[gbm_feature]
    return glm.relativity_curve(df, col, fn(np.asarray(grid, float))).relativity.tolist()


def top_interactions(model: PoissonGBM, df: pd.DataFrame, n: int = 600, k: int = 10,
                     seed: int = 0) -> pd.DataFrame:
    """Rank feature pairs by mean |SHAP interaction value|.

    SHAP's own tree parser mishandles LightGBM's native categorical splits (its interaction
    values fail to add up to LightGBM's SHAP values), so pairs are ranked on an *interaction
    probe*: the same model refit with categoricals as ordinal codes, which SHAP parses
    exactly. The additivity check below enforces that.
    """
    import shap

    probe = PoissonGBM(model.features, params=dict(model.params), categorical=False,
                       num_boost_round=max(model.booster_.best_iteration, 1))
    probe.fit(df, df[C.CLAIM_COUNT], df["exposure"])
    rng = np.random.default_rng(seed)
    sample = probe.frame(df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)])
    inter = shap.TreeExplainer(probe.booster_).shap_interaction_values(sample)
    native = probe.booster_.predict(sample, pred_contrib=True)[:, :-1]
    if not np.allclose(inter.sum(axis=2), native, atol=1e-4):
        raise RuntimeError("SHAP interaction values disagree with LightGBM pred_contrib")
    strength = np.abs(inter).mean(axis=0)
    np.fill_diagonal(strength, 0.0)
    p = len(model.features)
    rows = [{"a": model.features[i], "b": model.features[j], "strength": float(2 * strength[i, j])}
            for i in range(p) for j in range(i + 1, p)]
    out = pd.DataFrame(rows).sort_values("strength", ascending=False)
    return out.head(k).reset_index(drop=True)


# Interaction terms the GLM can carry, per GBM feature (patsy expressions on GLM columns).
GLM_INTERACTION_TERM = {
    "tm_annual_miles": "tm_log_annual_miles",
    "Brake.08miles": "np.log1p(tm_harsh_brake)",
    "Accel.08miles": "np.log1p(tm_harsh_accel)",
    "tm_days_driven_share": "tm_days_driven_share",
    "Avgdays.week": "Avgdays_week",
    "Pct.drive.wkend": "Pct_drive_wkend",
    "Insured.age": "Insured_age",
    "Credit.score": "Credit_score",
    "Years.noclaims": "Years_noclaims",
    "Car.age": "Car_age",
    "Region": "C(Region)",
    "Marital": "C(Marital)",
    "Car.use": "C(Car_use)",
    "Insured.sex": "C(Insured_sex)",
}


def glm_interaction_terms(pairs: pd.DataFrame, n_terms: int = 3) -> list[str]:
    terms = []
    for a, b in zip(pairs.a, pairs.b, strict=True):
        if a in GLM_INTERACTION_TERM and b in GLM_INTERACTION_TERM:
            terms.append(f"{GLM_INTERACTION_TERM[a]}:{GLM_INTERACTION_TERM[b]}")
        if len(terms) == n_terms:
            break
    return terms
