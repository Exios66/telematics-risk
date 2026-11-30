"""Real-data check on the Irish fleet telematics set (Murphy et al., Mendeley Data, 2024).

Question: do the behaviours that carry the signal in the synthetic model (mileage, harsh
braking and acceleration) also separate real claimants from non-claimants?

What this can and cannot show:
* 354 drivers and 62 at-fault claims: an association test, not a model to deploy.
* Claims cover 2020-2021; the driving data covers April 2021 to April 2022. Most claims
  therefore precede the monitoring, so this asks "do drivers with a claim history drive
  differently?", not "does driving predict the next claim". (Drivers also got feedback and
  coaching during monitoring, which narrows differences.)

Method: aggregate weeks to one row per driver; turn counts into rates per 1,000 km; for each
behaviour report the claim rate in the top vs. bottom half, a one-feature Poisson rate ratio
per standard deviation of log(rate), and the AUC for "has any claim", with bootstrap
intervals. All drivers share the same two-year claims window, so no exposure offset is used.

Usage: ``python -m telematics_risk.realdata``
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from . import config as C
from .data import sha256

FLEET_DIR = C.DATA_RAW / "irish_fleet"
FLEET_FILE = "weekly_driving_profiles.csv"
FLEET_URL = ("https://data.mendeley.com/public-files/datasets/zf5zv7d8rs/files/"
             "166783b0-0fa6-4475-ac2b-a210d4cef05e/file_downloaded")
FLEET_SHA256 = "02cc0757b134a0faaf68a486c6da3346f4d78fcea188f8192b72fcff2f4e18e5"

EVENTS = {
    "harsh_braking": "Harsh braking",
    "harsh_acceleration": "Harsh acceleration",
    "speeding_serious": "Serious speeding (20+ km/h over)",
    "forward_collision": "Forward-collision warnings",
    "too_close_distance": "Tailgating warnings",
    "distracted_driver": "Distraction warnings",
    "driver_making_calls": "Phone-call warnings",
    "fatigue_driving": "Fatigue warnings",
    "lane_departure": "Lane departures without indicator",
}
CONTEXT = {
    "km_per_week": "Kilometres per week",
    "motorway": "Share on motorways",
    "rural": "Share on rural roads",
    "congested": "Share in congestion",
}
# The two that mirror the synthetic model's key behaviours (mileage, harsh events).
MIRRORS = {"km_per_week": "tm_annual_miles", "harsh_braking": "Brake.08miles",
           "harsh_acceleration": "Accel.08miles"}


def download(force: bool = False):
    FLEET_DIR.mkdir(parents=True, exist_ok=True)
    path = FLEET_DIR / FLEET_FILE
    if path.exists() and not force:
        if sha256(path) != FLEET_SHA256:
            raise ValueError(f"Checksum mismatch for cached {path}; delete it and run "
                             "`make realdata` again")
        return path
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(FLEET_URL, tmp)
    if sha256(tmp) != FLEET_SHA256:
        tmp.unlink()
        raise ValueError("Checksum mismatch for the fleet file")
    tmp.rename(path)
    return path


def driver_table(weekly: pd.DataFrame) -> pd.DataFrame:
    g = weekly.groupby("driver_id")
    km = g.total_distance.sum()
    out = pd.DataFrame({
        "weeks": g.size(),
        "km": km,
        "km_per_week": km / g.size(),
        "claims": g.claims_count.max(),
    })
    for col in EVENTS:
        out[col] = g[col].sum() / km * 1000  # events per 1,000 km
    for col in ("motorway", "rural", "congested"):
        # distance-weighted share across weeks
        out[col] = (weekly[col] * weekly.total_distance).groupby(weekly.driver_id).sum() / km
    return out.reset_index()


def _rate_ratio(x: np.ndarray, y: np.ndarray) -> float:
    z = np.log1p(x)
    z = (z - z.mean()) / (z.std() or 1.0)
    r = sm.GLM(y, sm.add_constant(z), family=sm.families.Poisson()).fit()
    return float(np.exp(r.params[1]))


def analyse(drivers: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    y = drivers.claims.to_numpy(float)
    any_claim = (y > 0).astype(int)
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows = []
    for col, label in {**CONTEXT, **EVENTS}.items():
        x = drivers[col].to_numpy(float)
        hi = x > np.median(x)
        rr = _rate_ratio(x, y)
        auc = roc_auc_score(any_claim, x)
        boots_rr, boots_auc = [], []
        for i in idx:
            if any_claim[i].min() == any_claim[i].max():
                continue
            boots_rr.append(_rate_ratio(x[i], y[i]))
            boots_auc.append(roc_auc_score(any_claim[i], x[i]))
        rows.append({
            "feature": col, "label": label, "mirrors_synthetic": MIRRORS.get(col),
            "claims_per_driver_top_half": float(y[hi].mean()),
            "claims_per_driver_bottom_half": float(y[~hi].mean()),
            "rate_ratio_per_sd": rr,
            "rr_lo": float(np.quantile(boots_rr, 0.025)),
            "rr_hi": float(np.quantile(boots_rr, 0.975)),
            "auc": float(auc), "auc_lo": float(np.quantile(boots_auc, 0.025)),
            "auc_hi": float(np.quantile(boots_auc, 0.975)),
            "median_claimants": float(np.median(x[any_claim == 1])),
            "median_non_claimants": float(np.median(x[any_claim == 0])),
        })
    res = pd.DataFrame(rows)
    return {
        "drivers": len(drivers), "claims": int(y.sum()), "claimants": int(any_claim.sum()),
        "weeks": int(drivers.weeks.sum()), "km": float(drivers.km.sum()),
        "features": json.loads(res.to_json(orient="records", double_precision=4)),
    }


def detectable_rate_ratio(claims: int, power: float = 0.80, alpha: float = 0.05) -> float:
    """Smallest per-SD rate ratio a one-feature Poisson model detects with ``claims`` claims:
    SE(log RR) is about 1 / sqrt(claims) for a standardized covariate."""
    from scipy.stats import norm

    return float(np.exp((norm.ppf(1 - alpha / 2) + norm.ppf(power)) / np.sqrt(claims)))


def synthetic_comparators() -> dict:
    """Same one-feature rate ratio per SD of log(rate), on the synthetic training data, with
    the exposure offset (synthetic policies differ in time on risk)."""
    from . import data
    from . import features as F

    tr = F.FeaturePipeline().fit((s := data.split(data.load()))["train"]).transform(s["train"])
    y = tr[C.CLAIM_COUNT].to_numpy(float)
    off = np.log(tr["exposure"].to_numpy(float))
    out = {}
    for real, syn in MIRRORS.items():
        z = np.log1p(tr[syn].to_numpy(float))
        z = (z - z.mean()) / z.std()
        r = sm.GLM(y, sm.add_constant(z), family=sm.families.Poisson(), offset=off).fit()
        lo, hi = np.exp(r.conf_int()[1])
        out[real] = {"synthetic_feature": syn, "rate_ratio_per_sd": float(np.exp(r.params[1])),
                     "lo": float(lo), "hi": float(hi)}
    return out


def main() -> dict:
    weekly = pd.read_csv(download())
    out = analyse(driver_table(weekly))
    out["detectable_rate_ratio_80pct_power"] = detectable_rate_ratio(out["claims"])
    out["tests"] = len(out["features"])
    out["expected_false_positives_at_5pct"] = 0.05 * len(out["features"])
    out["synthetic_comparators"] = synthetic_comparators()
    (C.REPORTS / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out["features"]).to_csv(C.REPORTS / "tables" / "real_data_check.csv",
                                         index=False)
    (C.FIGURES / "data").mkdir(parents=True, exist_ok=True)
    with open(C.FIGURES / "data" / "real_data_check.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"{out['drivers']} drivers, {out['claims']} claims; detectable RR/SD at 80% power: "
          f"{out['detectable_rate_ratio_80pct_power']:.2f}")
    for v in out["synthetic_comparators"].values():
        print(f"  synthetic {v['synthetic_feature']}: RR/SD {v['rate_ratio_per_sd']:.2f}")
    for r in out["features"]:
        print(f"  {r['label']:<38} RR/SD {r['rate_ratio_per_sd']:.2f} "
              f"[{r['rr_lo']:.2f}, {r['rr_hi']:.2f}]  AUC {r['auc']:.2f} "
              f"[{r['auc_lo']:.2f}, {r['auc_hi']:.2f}]")
    return out


if __name__ == "__main__":
    main()
