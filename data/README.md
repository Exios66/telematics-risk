# Data card

## Primary dataset: synthetic driver telematics

| | |
|---|---|
| **Source** | So, B., Boucher, J.-P. and Valdez, E. A. (2021). "Synthetic Dataset Generation of Driver Telematics." *Risks* 9(4), 58. <https://www.mdpi.com/2227-9091/9/4/58> |
| **Host** | Emiliano Valdez's data page, "Datasets for Driver Telematics": <http://www2.math.uconn.edu/~valdez/data.html> |
| **File** | `telematics_syn-032021.csv`, 36.7 MB, SHA-256 `558a9f7a5d1833a153dcc5f3c32218a4882ead6f3ecaca3338b3cbf4b13610c4` (downloaded 2026-11-30) |
| **Rows / columns** | 100,000 policies, 52 columns |
| **Real or synthetic** | **Synthetic.** The authors emulated it from a real Canadian usage-based insurance program (2013 to 2016) whose raw data cannot be shared. Nothing here is a real driver. |
| **License** | The paper is CC BY 3.0 (per the MDPI page). The data page states no license, only the citation, so the CSV is **not** re-hosted in this repository: `make data` downloads it from the authors' host and verifies the checksum, including on a copy already downloaded. |

### Columns

* **Exposure:** `Duration`, days on risk (27 to 366). Exposure in years = `Duration / 365.25`.
* **Traditional rating factors (10):** `Insured.age`, `Insured.sex`, `Car.age`, `Marital`, `Car.use`, `Credit.score`, `Region`, `Annual.miles.drive` (self-reported, arrives pre-banded at 10k/15k/20k km and so on), `Years.noclaims`, `Territory` (55 codes).
* **Telematics (39):** `Annual.pct.driven`, `Total.miles.driven` (observed period only), `Pct.drive.{mon..sun}`, `Pct.drive.{2,3,4}hrs` (share of driving in trips over 2/3/4 hours: the source's one-line descriptions can be read as driving *within* each duration, but the averages, 0.39%, 0.09% and 0.02%, fall with each hour, which fits only the trips-over reading), `Pct.drive.wkday` / `wkend`, `Pct.drive.rush am` / `rush pm`, `Avgdays.week`, `Accel.{06,08,09,11,12,14}miles` and `Brake.{…}miles` (sudden accelerations / brakes of at least 6 to 14 mph/s, per 1,000 miles), `Left.turn.intensity{08..12}` and `Right.turn.intensity{08..12}` (turns per 1,000 miles above an intensity).
* **Responses (2):** `NB_Claim` (0: 95,728; 1: 4,061; 2: 200; 3: 11) and `AMT_Claim` (aggregate amount; 408 claimants have a zero amount).

### Things checked on day one (and how the code handles them)

| Finding | Handling |
|---|---|
| No night-driving field exists; time of day is only rush-hour AM/PM shares. | Chart 1 uses mileage, harsh braking and rush-hour share. |
| Claims scale with exposure^1.87, not exposure^1: six-month policies claim at 0.022 per year on risk vs. 0.056 for annual ones. | Exposure stays the Poisson offset, and policy term (half-year / partial / annual) is added as a rating factor. The data has no contract-term field, so the term is read from `Duration`: 89% of policies sit exactly on a six-month (181 to 184 days) or annual (364 to 366) length; the rest look like cancellations, which a quote cannot know. A filed plan would use the contracted term. |
| Territory 11 has 52 policies and zero claims, which makes its GLM coefficient diverge. | Territories with < 300 training policies fold into the base territory. |
| Event and turn rates explode for very low-mileage drivers (up to 621 harsh events per 1,000 miles from a handful of trips). | Heavy-tailed fields are capped at the training 99th percentile. |
| `Annual.pct.driven` is days driven ÷ 365 whatever the time on risk (every value × 365 is a whole number), so it partly encodes the policy term: its 99th percentile is 0.54 for six-month policies and 1.00 for annual ones. | Models use days driven ÷ days insured (`tm_days_driven_share`), capped at 1 because the synthetic file gives some drivers more driving days than insured days. |
| `Total.miles.driven` covers the observed period, so it partly re-encodes exposure. | Models use annualized mileage. |
| `Car.age` takes -1 and -2 (next-model-year vehicles). | Floored at 0. |

## Secondary dataset (real-data check): Irish fleet telematics

| | |
|---|---|
| **Source** | Murphy et al., University of Limerick, Irish fleet telematics with at-fault claims, Mendeley Data (2024), <https://data.mendeley.com/datasets/zf5zv7d8rs/1> (file `weekly_driving_profiles.csv`) |
| **License** | CC BY 4.0. Still not re-hosted: `make realdata` downloads the file and verifies its SHA-256 (`02cc0757…e18e5`). |
| **Coverage** | 354 commercial drivers, 12,528 driver-weeks and 8.1 million km of driving (April 2021 to April 2022); 62 at-fault claims from 56 drivers (2020 to 2021). |
| **Real or synthetic** | **Real.** |

**What the check does.** The data is aggregated to one row per driver: weekly kilometres, road-type shares, and event rates per 1,000 km for harsh braking and acceleration, speeding and the in-cab camera warnings. For each behaviour, a one-feature Poisson model (claims ~ standardized log rate; no offset, since every driver shares the same two-year claims window) gives a rate ratio per standard deviation with a 2,000-draw bootstrap interval, plus an AUC for "had any claim." Per-SD ratios use each population's own spread, so they are not compared across sets. For the three behaviours both sets record (mileage, harsh braking, harsh acceleration), the fleet measures are converted to the synthetic set's units (km per week to miles per year; events per 1,000 km to per 1,000 miles) and both sets get a rate ratio per doubling. The models are fitted on log(1 + rate), which tracks log(rate) only for large values, so each ratio is the effect of doubling the behaviour from that set's own median rather than 2 raised to the slope. The synthetic model keeps its exposure offset; the fleet model has none.

**What it found.** With 62 claims, a rate ratio of about 1.43 per SD is the smallest effect detectable at 80% power. Per doubling, in common units, the fleet's mileage (1.21, interval 0.91 to 1.74), harsh braking (0.98, 0.87 to 1.08) and harsh acceleration (1.00, 0.97 to 1.01) all sit below their synthetic values (1.88, 1.27 and 1.09). The two devices count harsh events at their own thresholds, so those two comparisons are approximate. Per SD, only lane departures without indicating (1.35) and motorway share (1.33) clear 1.0. With 13 tests at the 5% level, 0.65 false positives are expected, and two or more would occur by chance about one time in seven. Results are in `reports/tables/real_data_check.csv`; the chart is `reports/figures/chart8_real_data_check.png`.

**Caveats.** These are full-time commercial drivers, so mileage varies far less than in personal auto. They were coached during monitoring. Their claims (2020 to 2021) come before the driving data starts, so this tests whether drivers with a claim history drive differently, not whether driving predicts the next claim. The check shows the synthetic relationships cannot be taken as given. It does not show they are wrong for personal auto.
