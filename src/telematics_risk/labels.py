"""Human-readable names for model features (charts, case study, memo)."""

from __future__ import annotations

LABELS = {
    "tm_annual_miles": "Annual miles (device)",
    "tm_log_annual_miles": "Annual miles (device, log)",
    "tm_days_driven_share": "Share of insured days driven",
    "Annual.pct.driven": "Days driven ÷ 365 (raw field)",
    "Avgdays.week": "Days driven per week",
    "Credit.score": "Credit score",
    "Territory": "Territory",
    "policy_term": "Policy term",
    "Car.age": "Vehicle age",
    "Insured.age": "Driver age",
    "Insured.sex": "Sex",
    "Marital": "Marital status",
    "Car.use": "Vehicle use",
    "Region": "Urban / rural",
    "Annual.miles.drive": "Annual miles (self-reported)",
    "Years.noclaims": "Years without a claim",
    "Brake.08miles": "Harsh brakes per 1,000 mi",
    "Accel.08miles": "Harsh accelerations per 1,000 mi",
    "Accel.06miles": "Mild accelerations (6 mph/s) per 1,000 mi",
    "Brake.06miles": "Mild brakes (6 mph/s) per 1,000 mi",
    "Pct.drive.rush am": "Share of driving, morning rush",
    "Pct.drive.rush pm": "Share of driving, evening rush",
    "Pct.drive.wkend": "Share of driving on weekends",
    "Pct.drive.wkday": "Share of driving on weekdays",
    "Pct.drive.2hrs": "Share of time in 2h+ trips",
    "Pct.drive.3hrs": "Share of time in 3h+ trips",
    "Pct.drive.4hrs": "Share of time in 4h+ trips",
    "tm_harsh_brake": "Harsh brakes per 1,000 mi",
    "tm_harsh_accel": "Harsh accelerations per 1,000 mi",
    "tm_severe_events": "Severe accel/brake events per 1,000 mi",
    "tm_rush_share": "Share of driving in rush hour",
    "tm_long_trip_share": "Share of time in 2h+ trips",
}
DAYS = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thr": "Thursday",
        "fri": "Friday", "sat": "Saturday", "sun": "Sunday"}


def feature_label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    if name.startswith("Pct.drive.") and name[10:] in DAYS:
        return f"Share of driving on {DAYS[name[10:]]}"
    for kind in ("Accel", "Brake"):
        mid = name[len(kind) + 1:-5]
        if name.startswith(f"{kind}.") and name.endswith("miles") and mid.isdecimal():
            lvl = int(mid)
            verb = "accelerations" if kind == "Accel" else "brakes"
            return f"{verb.capitalize()} ≥{lvl} mph/s per 1,000 mi"
    for side in ("Left", "Right"):
        if name.startswith(f"{side}.turn.intensity"):
            return f"{side} turns, intensity {name[-2:]}, per 1,000 mi"
    return name
