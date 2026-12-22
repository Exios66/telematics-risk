"""Contested rating factors: build every model with and without credit score and sex.

Questions answered:
1. How much lift does each model lose when the contested factors are removed?
2. Do tier assignments shift by sex when they are removed (tier migration)?
3. Does any version mis-price one sex (actual-to-expected by sex)?
4. Can the remaining features reconstruct the removed ones (proxy check)? Colorado SB21-169
   style testing asks this of external data; a high AUC would mean dropping a factor
   changes little.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import ae_interval

VARIANTS: dict[str, tuple[str, ...]] = {
    "all_factors": (),
    "no_sex": ("Insured.sex",),
    "no_credit": ("Credit.score",),
    "no_sex_no_credit": ("Insured.sex", "Credit.score"),
}


def tier_mix_by_group(tier: np.ndarray, group: pd.Series) -> pd.DataFrame:
    t = pd.crosstab(np.asarray(group), np.asarray(tier), normalize="index")
    t.columns = [int(c) for c in t.columns]
    return t


def ae_by_group(y, mu, group) -> pd.Series:
    d = pd.DataFrame({"y": y, "mu": mu, "g": np.asarray(group)}).groupby("g").sum()
    return d.y / d.mu


AGE_BANDS = ((0, "16-24"), (25, "25-34"), (35, "35-44"), (45, "45-54"), (55, "55-64"),
             (65, "65+"))
CREDIT_BANDS = ((0, "Under 700"), (700, "700-749"), (750, "750-799"), (800, "800-849"),
                (850, "850+"))


def _band(v: pd.Series, bands) -> np.ndarray:
    starts, names = zip(*bands, strict=True)
    return np.asarray(names, object)[np.searchsorted(starts, v.to_numpy(float), "right") - 1]


def groups(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Every driver's group on each attribute the outcomes are checked by."""
    return {"Sex": df["Insured.sex"].astype(str).to_numpy(object),
            "Age": _band(df["Insured.age"], AGE_BANDS),
            "Region": df["Region"].astype(str).to_numpy(object),
            "Credit score": _band(df["Credit.score"], CREDIT_BANDS)}


def group_order(attribute: str, names) -> list[str]:
    known = {"Age": AGE_BANDS, "Credit score": CREDIT_BANDS}.get(attribute)
    return [n for _, n in known if n in set(names)] if known else sorted(set(names))


def ae_table(y, mu, cells: dict[str, np.ndarray], alpha: float = 0.05) -> list[dict]:
    """Actual-to-expected for every group of every attribute, with exact Poisson intervals.

    ``lo``/``hi`` are ordinary intervals for reading one group. ``family_lo``/``family_hi`` split
    ``alpha`` across every group in the table, so that if the model were right everywhere the
    chance of *any* of them missing 1 would be at most ``alpha``."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    rows = []
    for attr, g in cells.items():
        for name in group_order(attr, g):
            m = g == name
            rows.append({"attribute": attr, "group": str(name), "drivers": int(m.sum()),
                         "claims": float(y[m].sum()), "expected": float(mu[m].sum())})
    k, e = (np.array([r[c] for r in rows]) for c in ("claims", "expected"))
    ae, lo, hi = ae_interval(k, e, alpha)
    _, flo, fhi = ae_interval(k, e, alpha / len(rows))
    for i, r in enumerate(rows):
        r.update(ae=float(ae[i]), lo=float(lo[i]), hi=float(hi[i]), family_lo=float(flo[i]),
                 family_hi=float(fhi[i]))
    return rows


def migration(tier_a: np.ndarray, tier_b: np.ndarray) -> float:
    """Share of drivers whose tier changes between two model versions."""
    return float(np.mean(np.asarray(tier_a) != np.asarray(tier_b)))


def proxy_auc(df: pd.DataFrame, features: list[str], target: pd.Series, seed: int = 0) -> float:
    """Cross-validated AUC of predicting a binary protected attribute from ``features``."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold

    X = df[features].copy()
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) in ("str", "string", "category"):
            X[c] = X[c].astype("category")
    y = np.asarray(target).astype(int)
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               verbose=-1, random_state=seed,
                               deterministic=True, force_row_wise=True)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, oof))


def proxy_r2(df: pd.DataFrame, features: list[str], target: pd.Series, seed: int = 0) -> float:
    """Cross-validated R^2 of predicting a continuous attribute (credit score)."""
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    X = df[features].copy()
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) in ("str", "string", "category"):
            X[c] = X[c].astype("category")
    y = np.asarray(target, float)
    oof = np.zeros(len(y))
    for tr, va in KFold(3, shuffle=True, random_state=seed).split(X):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1,
                              random_state=seed, deterministic=True, force_row_wise=True)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict(X.iloc[va])
    return float(1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
