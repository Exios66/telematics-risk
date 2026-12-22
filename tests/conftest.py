"""A small synthetic fixture with the real dataset's schema, so tests never need the CSV."""

import numpy as np
import pandas as pd
import pytest

from telematics_risk import config as C


def make_fixture(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Duration": rng.choice([182, 365, 366, 250], n, p=[0.25, 0.4, 0.3, 0.05]),
        "Insured.age": rng.integers(18, 85, n),
        "Insured.sex": rng.choice(["Male", "Female"], n),
        "Car.age": rng.integers(-2, 15, n),
        "Marital": rng.choice(["Married", "Single"], n),
        "Car.use": rng.choice(["Commute", "Private", "Commercial", "Farmer"], n,
                              p=[0.5, 0.45, 0.03, 0.02]),
        "Credit.score": rng.integers(450, 900, n).astype(float),
        "Region": rng.choice(["Urban", "Rural"], n),
        "Annual.miles.drive": rng.choice([3106.855, 6213.71, 9320.565, 12427.42, 18641.13], n),
        "Years.noclaims": rng.integers(0, 60, n),
        "Territory": rng.choice([11, 20, 30, 40], n, p=[0.01, 0.39, 0.3, 0.3]),
    })
    for c in C.TELEMATICS:
        df[c] = rng.gamma(2.0, 1.0, n)
        if c.startswith("Pct."):  # shares of driving, 0 to 1
            df[c] = 1 - np.exp(-df[c] / 8)
    df["Annual.pct.driven"] = rng.uniform(0.01, 1, n)
    df["Total.miles.driven"] = rng.gamma(2.0, 2500, n) * df.Duration / 365
    df["Avgdays.week"] = rng.uniform(1, 7, n)
    exposure = df.Duration / C.DAYS_PER_YEAR
    rate = 0.05 * np.exp(0.6 * (np.log1p(df["Total.miles.driven"] / exposure) - 8.5))
    df["NB_Claim"] = rng.poisson(rate * exposure)
    df["AMT_Claim"] = np.where(df.NB_Claim > 0, rng.gamma(2.0, 2500, n) * df.NB_Claim, 0.0)
    return df[C.EXPECTED_COLUMNS]


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    df = make_fixture()
    df["exposure"] = df["Duration"] / C.DAYS_PER_YEAR
    df["policy_id"] = np.arange(len(df))
    return df
