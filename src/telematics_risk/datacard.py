"""Day-one data facts quoted by the data card, the case study and the memo.

Writes ``reports/data_facts.json``. Usage: ``python -m telematics_risk.datacard``
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config as C
from . import data
from . import features as F


def facts(df: pd.DataFrame) -> dict:
    y = df[C.CLAIM_COUNT].to_numpy(float)
    logw = np.log(df["exposure"].to_numpy(float))
    # If claims were proportional to time on risk, this coefficient would be 1.0.
    r = sm.GLM(y, sm.add_constant(logw), family=sm.families.Poisson()).fit()
    lo, hi = r.conf_int()[1]
    d = F.add_derived(df)
    by_term = d.groupby(F.TERM).agg(policies=(C.CLAIM_COUNT, "size"),
                                    claims=(C.CLAIM_COUNT, "sum"), exposure=("exposure", "sum"))
    by_term["freq"] = by_term.claims / by_term.exposure
    terr = df.groupby("Territory").agg(n=(C.CLAIM_COUNT, "size"), claims=(C.CLAIM_COUNT, "sum"))
    sparse = terr[terr.n < 300]
    miles = pd.qcut(d[F.ANNUAL_MILES], 10, labels=False)
    g = d.groupby(miles).agg(c=(C.CLAIM_COUNT, "sum"), e=("exposure", "sum"))
    dec = (g.c / g.e).to_numpy()
    return {
        "exposure_elasticity": float(r.params[1]), "exposure_elasticity_ci": [float(lo), float(hi)],
        "frequency_by_term": json.loads(by_term.reset_index().to_json(orient="records")),
        # The data has days on risk, not the contracted term: share on a six-month or annual length
        "share_on_standard_term": float(df[C.DURATION].between(181, 184).mean()
                                        + df[C.DURATION].between(364, 366).mean()),
        # days driven / 365 whatever the time on risk: the top of its range tracks the term
        "days_driven_raw_p99_by_term": d.groupby(F.TERM)["Annual.pct.driven"].quantile(
            0.99).to_dict(),
        "sparse_territories": json.loads(sparse.reset_index().to_json(orient="records")),
        "mileage_decile_freq": dec.tolist(),
        "mileage_top_bottom_decile_ratio": float(dec[-1] / dec[0]),
        "max_event_rate": float(df[[f"Brake.{lv}miles" for lv in C.EVENT_LEVELS]].max().max()),
        "frequency_by_sex": (df.groupby("Insured.sex")[C.CLAIM_COUNT].sum()
                             / df.groupby("Insured.sex")["exposure"].sum()).to_dict(),
    }


def main() -> dict:
    out = facts(data.load())
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    with open(C.REPORTS / "data_facts.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1))
    return out


if __name__ == "__main__":
    main()
