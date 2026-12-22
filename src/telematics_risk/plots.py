"""Static PNG fallbacks for the case-study charts, rendered once per theme.

Every chart is drawn twice, from the same data, with a light and a dark token set (dark is
its own validated steps, not an inverted light chart), so neither version renders as a white
block on a dark page. Colors: the validated reference palette (categorical slots 1-3 pass the
all-pairs colour-vision checks in both modes; the blue ordinal ramp passes the ordinal checks).
Light-mode slots 2-3 sit under 3:1 contrast, so every multi-series chart is direct-labelled
or keyed with ink-coloured text.
All text is ``ink`` or ``ink2``, both at least 7:1 against the surface (WCAG AAA).

Usage: ``python -m telematics_risk.plots``
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config as C  # noqa: E402
from .evaluate import garwood_interval  # noqa: E402
from .labels import feature_label  # noqa: E402

DATA = C.FIGURES / "data"

THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#111111", "ink2": "#3d3d3d", "grid": "#e7e7e7",
        "axis": "#c2c2c2", "series": ["#257de0", "#f47230", "#00b894"],
        "ordinal": ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"],
        "seq": ["#cce3fd", "#0e3d7e"], "up": "#dc3c3d", "down": "#257de0", "ice": "#c2c2c2",
    },
    "dark": {
        "surface": "#191919", "ink": "#f5f5f5", "ink2": "#c8c8c8", "grid": "#303030",
        "axis": "#474747", "series": ["#338ced", "#e76624", "#00a888"],
        "ordinal": ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"],
        "seq": ["#1757ac", "#b6d5f8"], "up": "#eb6263", "down": "#338ced", "ice": "#474747",
    },
}

FONT = ["system-ui", "-apple-system", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]


def load(name: str) -> dict:
    with open(DATA / f"{name}.json") as f:
        return json.load(f)


def style(t: dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["ink"],
        "axes.labelcolor": t["ink"], "axes.edgecolor": t["axis"],
        "xtick.color": t["ink2"], "ytick.color": t["ink2"], "axes.grid": True,
        "grid.color": t["grid"], "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "font.family": "sans-serif", "font.sans-serif": FONT,
        "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": t["ink"], "axes.titlelocation": "left", "axes.titlepad": 10,
        "legend.frameon": False, "legend.labelcolor": t["ink"], "xtick.labelsize": 10,
        "ytick.labelsize": 10, "lines.linewidth": 2,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0,
        "ytick.minor.size": 0,
    })


def log_axis(ax, lo: float, hi: float, axis: str = "y") -> None:
    """Log scale with plain-number ticks at 1-2-5 steps and no minor ticks."""
    ticks = [m * 10.0**e for e in range(-4, 3) for m in (1, 2, 5) if lo <= m * 10.0**e <= hi]
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    a.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    (ax.set_ylim if axis == "y" else ax.set_xlim)(lo, hi)


def title(fig, t, text: str, sub: str) -> None:
    fig.text(0.01, 0.985, text, ha="left", va="top", fontsize=13, weight="bold",
             color=t["ink"])
    # a fixed 0.3-inch drop, so tall and short figures space title and subtitle alike
    fig.text(0.01, 0.985 - 0.3 / fig.get_figheight(), sub, ha="left", va="top", fontsize=10,
             color=t["ink2"])


def save(fig, name: str, theme: str) -> None:
    suffix = "" if theme == "light" else "-dark"
    fig.savefig(C.FIGURES / f"{name}{suffix}.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- charts
def chart1(t):
    d = load("chart1_frequency_by_band")
    panels = [("annual_miles", "Annual miles (device)"),
              ("harsh_brake", "Harsh brakes per 1,000 miles"),
              ("rush_hour_share", "Share of driving in rush hour")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    fig.subplots_adjust(top=0.8, bottom=0.24, left=0.06, right=0.99, wspace=0.08)
    for ax, (key, xlabel) in zip(axes, panels, strict=True):
        p = d[key]
        x = np.arange(len(p["bands"]))
        f = np.array(p["freq"])
        ax.bar(x, f, width=0.72, color=t["series"][0], zorder=2)
        ax.errorbar(x, f, yerr=[f - np.array(p["lo"]), np.array(p["hi"]) - f], fmt="none",
                    ecolor=t["ink2"], elinewidth=1, capsize=0, zorder=3)
        ax.axhline(d["portfolio_freq"], color=t["ink2"], lw=1, zorder=4)
        tilt = len(x) >= 8 or max(len(b) for b in p["bands"]) > 5
        ax.set_xticks(x, p["bands"], rotation=35 if tilt else 0,
                      ha="right" if tilt else "center", rotation_mode="anchor", fontsize=9)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Claims per policy-year")
    axes[-1].annotate("portfolio average", (len(d["rush_hour_share"]["bands"]) - 0.6,
                                            d["portfolio_freq"]), xytext=(0, 4),
                      textcoords="offset points", ha="right", fontsize=9, color=t["ink2"])
    mf = d["annual_miles"]["freq"]
    title(fig, t, "Telematics carries signal",
          f"Claim frequency by band, training data, 95% intervals. Mileage alone spans "
          f"{max(mf) / min(mf):.0f}x.")
    return fig


def chart2(t):
    d = load("chart2_lorenz")
    fig, ax = plt.subplots(figsize=(7, 5.6))
    fig.subplots_adjust(top=0.85, bottom=0.11, left=0.12, right=0.97)
    ax.plot([0, 1], [0, 1], color=t["axis"], lw=1)
    short = ["Traditional GLM", "Telematics GLM", "LightGBM"]
    for i, m in enumerate(d["models"]):
        ax.plot(m["x"], m["y"], color=t["series"][i], lw=2.4,
                label=f"{short[i]}   Gini {m['gini']:.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Share of exposure (safest drivers first)")
    ax.set_ylabel("Share of claims")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper left", fontsize=10.5, handlelength=1.6, labelspacing=0.6)
    ax.text(0.86, 0.87, "random order", rotation=45, transform_rotates_text=True,
            rotation_mode="anchor", ha="center", va="bottom", color=t["ink2"], fontsize=9)
    title(fig, t, "Telematics roughly doubles risk segmentation",
          "Ordered Lorenz curves, test set. The further below the diagonal, the better the "
          "ranking.")
    return fig


def chart3(t):
    d = load("chart3_double_lift")
    b = d["bins"]
    x = [r["bin"] for r in b]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.subplots_adjust(top=0.8, bottom=0.13, left=0.1, right=0.83)
    series = [("actual_rel", "Actual", t["ink"]), ("model_a_rel", "GBM", t["series"][0]),
              ("model_b_rel", "Telematics GLM", t["series"][1])]
    for key, name, color in series:
        yv = [r[key] for r in b]
        ax.plot(x, yv, color=color, marker="o", ms=5, mec=t["surface"], mew=1.5, label=name,
                lw=2 if key != "actual_rel" else 1.5)
        ax.annotate(name, (x[-1], yv[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=t["ink"], fontsize=9)
    ax.axhline(1, color=t["axis"], lw=1)
    ax.set_xticks(x)
    ax.set_xlabel("Decile of GBM ÷ GLM prediction")
    ax.set_ylabel("Frequency ÷ average")
    title(fig, t, "Where the models disagree, the GBM is closer",
          "Double-lift chart, test set. The better model tracks Actual.")
    return fig


def chart4(t):
    d = load("chart4_calibration")
    rows = d["deciles"]["gbm"]
    x = np.array([r["bin"] for r in rows])
    exp_ = np.array([r["expected_freq"] for r in rows])
    act = np.array([r["actual_freq"] for r in rows])
    claims = np.array([r["claims"] for r in rows])
    expo = np.array([r["exposure"] for r in rows])
    lo, hi = garwood_interval(claims, expo)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.subplots_adjust(top=0.8, bottom=0.13, left=0.11, right=0.97)
    ax.plot(x, exp_, color=t["series"][0], marker="o", ms=5, mec=t["surface"], mew=1.5,
            label="Predicted")
    # Lower endpoints cannot be 0 on a log axis; they are 0 only with 0 claims, in which case
    # the bar is clamped to the axis bottom and marked with a downward arrow (truncated).
    bottom = max(min(exp_.min(), lo[lo > 0].min() if (lo > 0).any() else exp_.min()) / 1.5,
                 1e-4)
    top = max(hi.max(), exp_.max()) * 1.3
    lo_draw = np.maximum(lo, bottom)
    ax.errorbar(x, act, yerr=[act - lo_draw, hi - act], fmt="o", color=t["series"][1], ms=6,
                mec=t["surface"], mew=1.5, elinewidth=1, ecolor=t["series"][1],
                label="Actual (95% interval)")
    trunc = lo <= 0
    if trunc.any():
        ax.plot(x[trunc], np.full(trunc.sum(), bottom), ls="none", marker="v", ms=7,
                color=t["series"][1], clip_on=False)
    log_axis(ax, bottom, top)
    ax.set_xticks(x)
    ax.set_xlabel("Decile of predicted frequency")
    ax.set_ylabel("Claims per policy-year (log)")
    ax.legend(loc="upper left", fontsize=9)
    ae = d["overall_ae"]["gbm"]
    title(fig, t, f"Calibrated: actual-to-expected {ae:.2f} on the test set",
          "LightGBM after recalibration. Low deciles hold few claims, hence wide intervals.")
    return fig


def chart5(t):
    d = load("chart5_shap")
    feats = d["features"][:10][::-1]
    cmap = LinearSegmentedColormap.from_list("seq", t["seq"])
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    fig.subplots_adjust(top=0.85, bottom=0.11, left=0.36, right=0.9)
    rng = np.random.default_rng(0)
    for i, f in enumerate(feats):
        s = np.array(f["shap"])
        v = np.array(f["value_norm"])
        jitter = _swarm_offsets(s, rng)
        ax.scatter(s, i + jitter, c=v, cmap=cmap, vmin=0, vmax=1, s=7, linewidths=0,
                   rasterized=True)
    ax.axvline(0, color=t["axis"], lw=1)
    ax.set_yticks(range(len(feats)), [feature_label(f["feature"]) for f in feats])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SHAP value on log claim frequency (right = riskier)")
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value", color=t["ink"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=t["ink"])
    title(fig, t, "What drives the GBM",
          "Top 10 features by mean |SHAP|; one dot per driver, 1,200 test drivers.")
    return fig


def _swarm_offsets(s: np.ndarray, rng) -> np.ndarray:
    """Cheap beeswarm: vertical spread proportional to local density."""
    hist, edges = np.histogram(s, bins=60)
    idx = np.clip(np.digitize(s, edges) - 1, 0, len(hist) - 1)
    dens = hist[idx] / hist.max()
    return (rng.uniform(-1, 1, len(s))) * 0.38 * np.sqrt(dens)


def chart5b(t):
    d = load("chart5_shap")
    drv = max((x for x in d["drivers"] if x["tier"] == 5), key=lambda x: x["pred_freq"])
    steps = drv["steps"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.36, right=0.95)
    cum = drv["base_log_freq"]
    for i, st in enumerate(steps):
        v = st["shap"]
        ax.barh(i, v, left=cum, height=0.66, color=t["up"] if v > 0 else t["down"], zorder=2)
        ax.annotate(f"{v:+.2f}", (cum + v if v > 0 else cum, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=t["ink2"])
        cum += v
    labels = [f"{feature_label(s['feature'])}"
              + (f" = {str(s['value']).replace('_', ' ')}" if s["value"] else "") for s in steps]
    ax.set_yticks(range(len(steps)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(drv["base_log_freq"], color=t["axis"], lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Log claim frequency, portfolio base → this driver")
    title(fig, t, f"One Tier 5 driver: {drv['pred_freq']:.2f} claims a year vs. "
                  f"{drv['base_freq']:.3f} at base",
          "SHAP waterfall. Red raises predicted frequency; blue lowers it.")
    return fig


def chart6(t):
    d = load("chart6_tiers_fairness")
    tt = d["tiers_test"]
    prog = d["programs"]["surcharge_and_discount"]
    fac = [prog["factors"][str(r["tier"])] for r in tt]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(top=0.78, bottom=0.14, left=0.07, right=0.98, wspace=0.25)
    x = np.arange(len(tt))
    ind = [r["indicated_factor"] for r in tt]
    # bars diverge from 1.0 (no change): down = discount indicated, up = surcharge indicated
    a1.bar(x, [v - 1 for v in ind], bottom=1, width=0.66, color=t["ordinal"], zorder=2,
           label="Indicated (test)")
    a1.scatter(x, fac, marker="D", s=40, color=t["ink"], zorder=3, label="Filed UBI factor")
    for i, r in enumerate(tt):
        a1.annotate(f"{r['indicated_factor']:.2f}", (i + 0.36, ind[i]), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=9,
                    color=t["ink2"])
    a1.axhline(1, color=t["axis"], lw=1)
    a1.set_xticks(x, [r["name"] for r in tt], fontsize=9.5)
    log_axis(a1, min(ind) * 0.6, max(ind) * 1.6)
    a1.set_ylabel("Factor on traditional rate (log)")
    a1.grid(axis="x", visible=False)
    a1.legend(loc="upper left", fontsize=9)
    a1.set_title("Indicated vs. filed factor (capped 0.70–1.25)", fontsize=10.5)

    mix = d["fairness"]["tier_mix_by_sex"]
    width = 0.2
    groups = [("all_factors", "Female", 0), ("all_factors", "Male", 1),
              ("no_sex_no_credit", "Female", 2), ("no_sex_no_credit", "Male", 3)]
    colors = [t["series"][0], t["series"][1], t["series"][0], t["series"][1]]
    for (v, sex, j), col in zip(groups, colors, strict=True):
        vals = [mix[v][sex][str(k)] for k in range(1, 6)]
        a2.bar(x + (j - 1.5) * width, vals, width=width * 0.9, color=col, zorder=2,
               alpha=1.0 if v == "all_factors" else 0.45,
               label=f"{sex}, {'all factors' if v == 'all_factors' else 'no sex, no credit'}")
    a2.set_xticks(x, [r["name"] for r in tt], fontsize=9)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_ylabel("Share of group")
    a2.grid(axis="x", visible=False)
    a2.legend(fontsize=9, loc="upper center", ncol=2)
    a2.set_ylim(0, 0.32)
    a2.set_title("Tier mix by sex, with and without contested factors", fontsize=10.5)
    title(fig, t, "From score to price, and who lands where",
          "Five equal tiers cut on GBM ÷ traditional GLM. Factors indicated on validation, "
          "shown on test.")
    return fig


def chart7(t):
    d = load("pdp_glm_vs_gbm")
    keys = ["tm_annual_miles", "Brake.08miles", "tm_days_driven_share", "Credit.score"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2))
    fig.subplots_adjust(top=0.72, bottom=0.16, left=0.06, right=0.99, wspace=0.25)
    for ax, k in zip(axes, keys, strict=True):
        p = d[k]
        g = np.array(p["grid"])
        ax.plot(g, p["glm_relativity"], color=t["series"][1], label="Telematics GLM")
        ax.plot(g, p["relativity"], color=t["series"][0], label="GBM (partial dependence)")
        ax.axhline(1, color=t["axis"], lw=1)
        ys = p["glm_relativity"] + p["relativity"]
        log_axis(ax, min(ys) * 0.85, max(ys) * 1.15)
        ax.set_xlabel(feature_label(k))
        if k == "tm_annual_miles":
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v / 1000:g}k" if v else "0"))
    axes[0].set_ylabel("Relativity to median (log)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=9,
               bbox_to_anchor=(0.99, 0.86))
    title(fig, t, "Two models, one story",
          "GLM relativities vs. GBM partial dependence, each relative to the feature's "
          "median.")
    return fig


def chart8(t):
    d = load("real_data_check")
    rows = sorted(d["features"], key=lambda r: r["rate_ratio_per_sd"])
    comps, fd = d["synthetic_comparators"], d["fleet_per_doubling"]
    names = {r["feature"]: r["label"] for r in d["features"]}
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.5, 8.2),
                                 gridspec_kw={"height_ratios": [len(rows), 2 * len(fd)]})
    fig.subplots_adjust(top=0.86, bottom=0.07, left=0.36, right=0.97, hspace=0.42)
    # Top: every fleet behaviour per SD of its own spread (a screen, not a comparison)
    for i, r in enumerate(rows):
        ax.plot([r["rr_lo"], r["rr_hi"]], [i, i], color=t["series"][0], lw=1.5)
        ax.plot(r["rate_ratio_per_sd"], i, "o", color=t["series"][0], ms=6, mec=t["surface"],
                mew=1.5)
    ax.axvline(1, color=t["axis"], lw=1)
    detect = d["detectable_rate_ratio_80pct_power"]
    ax.axvline(detect, color=t["ink2"], lw=1)
    ax.annotate("detectable at 80% power", (detect, len(rows) - 0.5),
                xytext=(4, 0), textcoords="offset points", fontsize=9, color=t["ink2"],
                va="center")
    log_axis(ax, 0.5, 2.5, axis="x")
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Fleet: rate ratio per standard deviation, 95% interval (log)")
    # Bottom: the behaviours both sets record, per doubling in the synthetic set's units
    keys = list(fd)[::-1]
    for i, k in enumerate(keys):
        a, c = fd[k], comps[k]
        bx.plot([a["lo"], a["hi"]], [i + 0.18] * 2, color=t["series"][0], lw=1.5)
        bx.plot(a["rate_ratio"], i + 0.18, "o", color=t["series"][0], ms=6, mec=t["surface"],
                mew=1.5, label="Irish fleet (95% interval)" if i == 0 else None)
        bx.plot([c["per_doubling_lo"], c["per_doubling_hi"]], [i - 0.18] * 2,
                color=t["series"][1], lw=1.5)
        bx.plot(c["rate_ratio_per_doubling"], i - 0.18, "o", mfc="none", mec=t["series"][1],
                ms=8, mew=2, label="Synthetic set (95% interval)" if i == 0 else None)
    bx.axvline(1, color=t["axis"], lw=1)
    log_axis(bx, 0.5, 2.5, axis="x")
    bx.set_yticks(range(len(keys)), [names[k] for k in keys], fontsize=9)
    bx.set_ylim(-0.6, len(keys) - 0.4)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("Rate ratio per doubling, in the synthetic set's units (log)")
    bx.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9, frameon=False)
    below = sum(fd[k]["hi"] < comps[k]["per_doubling_lo"] for k in fd)
    title(fig, t, "Real fleet data: the synthetic effects do not carry over",
          f"{d['drivers']} Irish fleet drivers, {d['claims']} at-fault claims. {below} of "
          f"{len(fd)} fleet intervals sit wholly below the synthetic interval.")
    return fig


def chart9(t):
    v = load("chart9_ae_by_group")["variants"]
    rows = list(zip(v["all_factors"], v["no_sex_no_credit"], strict=True))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 7.4))
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.24, right=0.97)
    for i, pair in enumerate(rows):
        for r, dy, c, name in zip(pair, (0.17, -0.17), t["series"], (
                "Filed model, all factors", "Refit without sex and credit"), strict=False):
            ax.plot([r["lo"], r["hi"]], [i + dy] * 2, color=c, lw=1.5)
            ring = {"mfc": "none", "mec": c, "ms": 7, "mew": 2} if dy < 0 else {
                "color": c, "ms": 6, "mec": t["surface"], "mew": 1.5}
            ax.plot(r["ae"], i + dy, "o", label=name if i == 0 else None, ls="none", **ring)
    ax.axvline(1, color=t["axis"], lw=1)
    ax.set_yticks(range(len(rows)), [f"{a['attribute']}: {a['group']}" for a, _ in rows],
                  fontsize=9)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Actual-to-expected claims, exact 95% Poisson interval")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9, frameon=False)
    title(fig, t, "Is the filed model calibrated for every group?",
          "Test set. Above 1.00, a group's claims exceed what the model expects.")
    return fig


CHARTS = {
    "chart1_frequency_by_band": chart1, "chart2_lorenz": chart2, "chart3_double_lift": chart3,
    "chart4_calibration": chart4, "chart5_shap_beeswarm": chart5,
    "chart5b_shap_waterfall": chart5b, "chart6_tiers_fairness": chart6,
    "chart7_glm_vs_gbm": chart7, "chart8_real_data_check": chart8,
    "chart9_ae_by_group": chart9,
}


def main() -> None:
    for theme, tokens in THEMES.items():
        style(tokens)
        for name, fn in CHARTS.items():
            save(fn(tokens), name, theme)
    print(f"wrote {2 * len(CHARTS)} PNGs to {C.FIGURES}")


if __name__ == "__main__":
    main()
