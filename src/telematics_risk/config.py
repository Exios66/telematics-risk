"""Paths, seeds and the canonical feature lists."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 20261130

DATA_URL = "https://www2.math.uconn.edu/~valdez/telematics_syn-032021.csv"
DATA_FILE = "telematics_syn-032021.csv"
# SHA-256 of the file as downloaded on 2026-11-30 (100,000 rows, 52 columns).
DATA_SHA256 = "558a9f7a5d1833a153dcc5f3c32218a4882ead6f3ecaca3338b3cbf4b13610c4"

DAYS_PER_YEAR = 365.25

# Responses and exposure (original column names).
CLAIM_COUNT = "NB_Claim"
CLAIM_AMOUNT = "AMT_Claim"
DURATION = "Duration"  # policy days observed; exposure in years = Duration / 365.25

# The 10 traditional rating factors plus policy term (Duration itself is the exposure).
TRADITIONAL = [
    "Insured.age",
    "Insured.sex",
    "Car.age",
    "Marital",
    "Car.use",
    "Credit.score",
    "Region",
    "Annual.miles.drive",  # self-reported mileage, as on a traditional application
    "Years.noclaims",
    "Territory",
    "policy_term",  # read from days on risk, not a quote-time field (see features.py)
]
CATEGORICAL = ["Insured.sex", "Marital", "Car.use", "Region", "Territory", "policy_term"]

# Factors that several states restrict or ban in personal-auto rating.
CONTESTED = ["Insured.sex", "Credit.score"]

DAYS = ["mon", "tue", "wed", "thr", "fri", "sat", "sun"]
EVENT_LEVELS = ["06", "08", "09", "11", "12", "14"]
TURN_LEVELS = ["08", "09", "10", "11", "12"]

# The 39 telematics fields recorded by the device.
TELEMATICS = (
    ["Annual.pct.driven", "Total.miles.driven"]
    + [f"Pct.drive.{d}" for d in DAYS]
    + ["Pct.drive.2hrs", "Pct.drive.3hrs", "Pct.drive.4hrs"]
    + ["Pct.drive.wkday", "Pct.drive.wkend", "Pct.drive.rush am", "Pct.drive.rush pm"]
    + ["Avgdays.week"]
    + [f"Accel.{lv}miles" for lv in EVENT_LEVELS]
    + [f"Brake.{lv}miles" for lv in EVENT_LEVELS]
    + [f"Left.turn.intensity{lv}" for lv in TURN_LEVELS]
    + [f"Right.turn.intensity{lv}" for lv in TURN_LEVELS]
)

RAW_TRADITIONAL = [c for c in TRADITIONAL if c != "policy_term"]
EXPECTED_COLUMNS = [DURATION, *RAW_TRADITIONAL, *TELEMATICS, CLAIM_COUNT, CLAIM_AMOUNT]

# Proposed monitoring thresholds for the model card (not tuned; a starting point for review).
MONITORING = {
    "ae_band": (0.90, 1.10),  # actual-to-expected by tier and by group, per review
    "gini_drop_alert": 0.05,  # absolute Gini drop vs. the filed run
    "tier_migration_alert": 0.10,  # share of renewing drivers changing tier
    "psi_alert": 0.25,  # population stability index on any telematics input
    "cadence": "quarterly",
}
