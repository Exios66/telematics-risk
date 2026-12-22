"""Price a file of drivers with the filed plan.

``python -m telematics_risk.score drivers.csv [--out scored.csv] [--program discount_only]``

The input has the dataset's own column names (``--columns`` lists the ones the plan reads). If it
also has ``base_premium``, the output adds ``premium``: base premium x off-balance x tier factor.
Exit codes: 0 every driver priced, 1 some rows could not be priced (each says why), 2 the file
could not be used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .data import read_csv_exact
from .rating_plan import REQUIRED, FiledPlan


def score_frame(plan: FiledPlan, df: pd.DataFrame, program: str) -> pd.DataFrame:
    out = plan.score(df, program).table
    if "base_premium" in df:
        base = pd.to_numeric(df["base_premium"], errors="coerce")
        bad = ~((base > 0) & (base < float("inf"))) & (out.problem == "")
        out.loc[bad, "problem"] = "base_premium is missing, not above 0 or not finite"
        out.insert(len(out.columns) - 1, "premium",
                   (base * out.factor_after_off_balance).where(out.problem == "").round(2))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m telematics_risk.score",
                                 description="Price a file of drivers with the filed plan.")
    ap.add_argument("drivers", type=Path, nargs="?", help="CSV, one row per driver")
    ap.add_argument("--out", type=Path, help="write the scores here (default: standard output)")
    ap.add_argument("--plan", type=Path, help="filed plan (default: reports/filed_plan.json)")
    ap.add_argument("--program", default="surcharge_and_discount",
                    choices=["surcharge_and_discount", "discount_only"])
    ap.add_argument("--columns", action="store_true", help="list the columns the plan reads")
    a = ap.parse_args(argv)
    if a.columns:
        print("\n".join(REQUIRED))
        return 0
    if a.drivers is None:
        ap.error("give a CSV of drivers, or --columns")
    try:
        if a.out and a.out.resolve() == a.drivers.resolve():
            raise ValueError("--out would overwrite the driver file")
        out = score_frame(FiledPlan.load(a.plan), read_csv_exact(a.drivers), a.program)
        out.to_csv(a.out or sys.stdout, index=False)
    except (OSError, ValueError) as e:
        print(f"cannot score {a.drivers}: {e}", file=sys.stderr)
        return 2
    bad = int((out.problem != "").sum())
    print(f"priced {len(out) - bad:,} of {len(out):,} drivers"
          + (f"; {bad:,} not priced, see the problem column" if bad else ""), file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
