"""LightGBM frequency (Poisson) and severity (Gamma) models.

Exposure enters as ``init_score = log(exposure) + log(base rate)``: the boosted trees then
learn log(frequency) relative to the portfolio rate, exactly as a GLM's offset and intercept
do. (LightGBM skips ``boost_from_average`` whenever an init score is supplied, so without the
base-rate term boosting starts at one claim per year and wastes thousands of rounds walking
down to ~0.05.)

Boosting does not preserve the GLM's balance property out of sample. The trees fit the
claim-free training drivers closely, so the model matches the training claim total but
under-predicts new drivers (validation A/E about 1.4 before recalibration). Path smoothing and
per-tree feature sampling reduce the drift at the same holdout deviance. ``calibrate`` then
fits a two-parameter Poisson recalibration on the validation set,
log(rate') = a + b * log(rate): ``a`` restores the balance property and ``b`` corrects any
over- or under-dispersed spread (it comes out near 1.0 here). The map is monotone, so the
ranking (and Gini) is untouched; test-set A/E by decile checks it. Monotone constraints encode
relationships that must hold for a rating plan to be defensible (more miles or more harsh
braking never lowers the predicted risk).
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .. import config as C
from ..evaluate import poisson_deviance

MONOTONE = {
    "tm_annual_miles": 1,
    "Annual.miles.drive": 1,
    "Years.noclaims": -1,
    "Credit.score": -1,
    "tm_harsh_brake": 1,
    "tm_harsh_accel": 1,
    "tm_severe_events": 1,
    **{f"Brake.{lv}miles": 1 for lv in ("08", "09", "11", "12", "14")},
    **{f"Accel.{lv}miles": 1 for lv in ("08", "09", "11", "12", "14")},
}

BASE_PARAMS = {
    "objective": "poisson",
    "learning_rate": 0.05,
    "feature_fraction": 0.5,
    "path_smooth": 50.0,  # shrinks leaf values toward the parent: slows the drift below
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "min_sum_hessian_in_leaf": 1e-3,
    "cat_smooth": 20.0,
    "monotone_constraints_method": "advanced",
    "verbose": -1,
    "num_threads": 0,
    # Same result whatever the thread count: fixed row-wise histograms, deterministic sums.
    "deterministic": True,
    "force_row_wise": True,
}

GRID = {
    "num_leaves": [7, 15, 31],
    "min_data_in_leaf": [300, 1000],
    "lambda_l2": [10.0],
}


def _as_frame(df: pd.DataFrame, features: list[str], cats: dict[str, pd.CategoricalDtype],
              as_codes: bool = False):
    X = df[features].copy()
    for c, dtype in cats.items():
        if c in X:
            X[c] = X[c].astype(str).astype(dtype)
            if as_codes:
                X[c] = X[c].cat.codes.astype(float)
    return X


@dataclass
class PoissonGBM:
    features: list[str]
    params: dict = field(default_factory=dict)
    num_boost_round: int = 5000
    booster_: lgb.Booster | None = None
    cats_: dict = field(default_factory=dict)
    cv_results_: pd.DataFrame | None = None
    objective: str = "poisson"
    categorical: bool = True  # False: categoricals enter as ordinal codes (interaction probe)
    base_: float = 0.0  # log of the training-set base rate (frequency or mean severity)
    cal_a_: float = 0.0  # recalibration intercept, fitted on validation by ``calibrate``
    cal_b_: float = 1.0  # recalibration slope

    def _params(self, extra: dict | None = None) -> dict:
        p = {**BASE_PARAMS, "objective": self.objective, "seed": C.SEED, **self.params,
             **(extra or {})}
        p["monotone_constraints"] = [MONOTONE.get(f, 0) for f in self.features]
        return p

    def _dataset(self, df, y, init, weight=None, reference=None):
        X = self.frame(df)
        cat_feats = [c for c in self.cats_ if c in self.features] if self.categorical else []
        return lgb.Dataset(X, label=np.asarray(y, float), init_score=init, weight=weight,
                           categorical_feature=cat_feats,
                           reference=reference, free_raw_data=False)

    def _set_base(self, y, exposure=None, weight=None) -> None:
        y = np.asarray(y, float)
        if self.objective == "poisson":
            self.base_ = float(np.log(y.sum() / np.asarray(exposure, float).sum()))
        else:
            w = np.ones_like(y) if weight is None else np.asarray(weight, float)
            self.base_ = float(np.log(np.sum(w * y) / np.sum(w)))

    def _init(self, exposure=None, n: int | None = None):
        if self.objective == "poisson":
            return np.log(np.asarray(exposure, float)) + self.base_
        return np.full(n, self.base_)

    def tune(self, df: pd.DataFrame, y, exposure, n_folds: int = 5,
             workers: int | None = None) -> dict:
        """Grid search with k-fold CV on the training set; folds stratified on any claim.

        Fits run side by side, one thread each (``workers`` defaults to the CPU count). Training
        is deterministic whatever the thread count, so this changes the time, not the result."""
        self.cats_ = {c: pd.CategoricalDtype(sorted(df[c].astype(str).unique()))
                      for c in C.CATEGORICAL if c in self.features}
        y, exposure = np.asarray(y, float), np.asarray(exposure, float)
        folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=C.SEED)
                     .split(df, y > 0))

        def fit_fold(job: tuple[dict, tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
            extra, (tr, va) = job
            # base rate from the training fold only, so held-out claims never set the offset
            base = np.log(y[tr].sum() / exposure[tr].sum())
            dtr = self._dataset(df.iloc[tr], y[tr], np.log(exposure[tr]) + base)
            dva = self._dataset(df.iloc[va], y[va], np.log(exposure[va]) + base, reference=dtr)
            b = lgb.train(self._params({**extra, "num_threads": 1}), dtr, self.num_boost_round,
                          valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
            mu = exposure[va] * np.exp(base) * b.predict(
                self.frame(df.iloc[va]), num_iteration=b.best_iteration, num_threads=1)
            return poisson_deviance(y[va], mu), b.best_iteration

        grid = [dict(zip(GRID.keys(), values, strict=True))
                for values in itertools.product(*GRID.values())]
        with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
            scores = list(pool.map(fit_fold, [(extra, f) for extra in grid for f in folds]))
        rows = []
        for i, extra in enumerate(grid):
            devs, iters = zip(*scores[i * n_folds:(i + 1) * n_folds], strict=True)
            rows.append({**extra, "cv_deviance": float(np.mean(devs)),
                         "cv_deviance_sd": float(np.std(devs)), "best_iter": int(np.mean(iters))})
        self.cv_results_ = pd.DataFrame(rows).sort_values("cv_deviance").reset_index(drop=True)
        best = self.cv_results_.iloc[0]
        self.params.update({k: (int(best[k]) if k != "lambda_l2" else float(best[k]))
                            for k in GRID})
        return self.params

    def fit(self, df, y, exposure, val_df=None, val_y=None, val_exposure=None, weight=None,
            val_weight=None) -> PoissonGBM:
        if not self.cats_:
            self.cats_ = {c: pd.CategoricalDtype(sorted(df[c].astype(str).unique()))
                          for c in C.CATEGORICAL if c in self.features}
        self._set_base(y, exposure, weight)
        dtr = self._dataset(df, y, self._init(exposure, len(df)), weight=weight)
        valid, cbs = [], []
        if val_df is not None:
            valid = [self._dataset(val_df, val_y, self._init(val_exposure, len(val_df)),
                                   weight=val_weight, reference=dtr)]
            cbs = [lgb.early_stopping(200, verbose=False)]
        self.booster_ = lgb.train(self._params(), dtr, self.num_boost_round, valid_sets=valid,
                                  callbacks=cbs)
        return self

    def raw_log_rate(self, df: pd.DataFrame) -> np.ndarray:
        """Uncalibrated log frequency (Poisson) or log severity (Gamma)."""
        return self.base_ + self.booster_.predict(
            self.frame(df), raw_score=True, num_iteration=self.booster_.best_iteration
        )

    def calibrate(self, df, y, exposure=None, weight=None, slope: bool = True) -> dict:
        """Fit log(rate') = a + b * log(rate) on held-out data (``slope=False``: b = 1)."""
        import statsmodels.api as sm

        self.cal_a_, self.cal_b_ = 0.0, 1.0
        z = self.raw_log_rate(df)
        y = np.asarray(y, float)
        if self.objective == "poisson":
            fam, off = sm.families.Poisson(), np.log(np.asarray(exposure, float))
        else:
            fam, off = sm.families.Gamma(link=sm.families.links.Log()), np.zeros(len(y))
        w = None if weight is None else np.asarray(weight, float)
        if slope:
            X = np.column_stack([np.ones_like(z), z])
            r = sm.GLM(y, X, family=fam, offset=off, var_weights=w).fit()
            self.cal_a_, self.cal_b_ = float(r.params[0]), float(r.params[1])
        else:
            r = sm.GLM(y, np.ones((len(z), 1)), family=fam, offset=off + z, var_weights=w).fit()
            self.cal_a_ = float(r.params[0])
        return {"intercept": self.cal_a_, "slope": self.cal_b_}

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return _as_frame(df, self.features, self.cats_, as_codes=not self.categorical)

    def predict(self, df: pd.DataFrame, exposure=None) -> np.ndarray:
        """Expected claim count given exposure (Poisson) or expected severity (Gamma)."""
        rate = np.exp(self.cal_a_ + self.cal_b_ * self.raw_log_rate(df))
        if self.objective == "poisson":
            return rate * (np.ones(len(df)) if exposure is None else np.asarray(exposure, float))
        return rate

    def shap_values(self, df: pd.DataFrame) -> tuple[np.ndarray, float]:
        """TreeSHAP contributions on the calibrated log-frequency scale (LightGBM's native
        ``pred_contrib``; identical to shap.TreeExplainer). The recalibration is linear in
        the log rate, so it rescales every contribution by the slope. Returns (values, base)."""
        contrib = self.booster_.predict(self.frame(df), pred_contrib=True,
                                        num_iteration=self.booster_.best_iteration)
        base = self.cal_a_ + self.cal_b_ * (float(contrib[0, -1]) + self.base_)
        return self.cal_b_ * contrib[:, :-1], base


def severity_gbm(features: list[str]) -> PoissonGBM:
    return PoissonGBM(
        features=features, objective="gamma", num_boost_round=2000,
        params={"num_leaves": 7, "min_data_in_leaf": 150, "lambda_l2": 10.0,
                "learning_rate": 0.02},
    )
