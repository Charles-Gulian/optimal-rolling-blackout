"""
Build a shared load shape from EIA-930 regional demand, detrended and normalized by its 1-in-2 peak.

    python data-scripts/eia_load.py [--respondent SW] [--detrend mean-divide|linear] [--tag lin] [--plot]

Reads every data/load-data/historical/EIA_hourly_load_*.csv (wide API dump)
and EIA_hourly_demand_{respondent}_*.csv (eia_demand.py output), keeps type D
for the respondent, drops non-positive hours, multi-hour dropouts (< 75% of the same
hour on neighbouring days) and single-hour spikes (> 15% off a 7 h rolling median),
interpolates them, and writes data/load-data/profiles/eia-{respondent}[-{tag}]/
EIA_load-profile_{year}.csv (UTC hourly). Growth is removed either by dividing
each year by the previous calendar year's mean (mean-divide; wrong when growth is
flat base load, which shrinks peaks) or by subtracting a straight line fitted to
the hourly series (linear; additive growth). The series is then divided by its
1-in-2 peak (median annual maximum), so 1 is the median-year peak.
--plot writes figures/eia_load_diagnostics_{respondent}[_{tag}].pdf.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "load-data" / "historical"
LOCAL_UTC_OFFSET_H = 7
SPIKE_TOL = 0.15
DROP_TOL = 0.25


def read_demand(respondent):
    """Hourly UTC demand (MW) for one respondent, merged across files, gaps interpolated."""
    parts = []
    for p in sorted(HIST.glob("EIA_hourly_load_*.csv")):
        df = pd.read_csv(p)
        df = df[(df["respondent"] == respondent) & (df["type"] == "D")]
        parts.append(pd.Series(df["value"].to_numpy(float), index=pd.to_datetime(df["period"], format="%Y-%m-%dT%H")))
    for p in sorted(HIST.glob(f"EIA_hourly_demand_{respondent}_*.csv")):
        df = pd.read_csv(p)
        parts.append(pd.Series(df["demand_mw"].to_numpy(float), index=pd.to_datetime(df["datetime_utc"])))
    if not parts:
        raise FileNotFoundError(f"no EIA files for {respondent} in {HIST}")
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="h"))
    s[s <= 0] = np.nan
    # Multi-hour dropouts (a BA missing from the aggregate): outside [1 - DROP_TOL, 1 + 2 DROP_TOL] of the
    # same hour's median over the two days either side. Done first so the spike rule below is not fooled.
    same_hour = pd.concat([s.shift(24 * k) for k in (-2, -1, 1, 2)], axis=1).median(axis=1)
    ratio = s / same_hour
    s[(ratio < 1 - DROP_TOL) | (ratio > 1 + 2 * DROP_TOL)] = np.nan
    # Single-hour spikes: > SPIKE_TOL off a centred 7 h rolling median, iterated.
    for _ in range(3):
        med = s.rolling(7, center=True, min_periods=3).median()
        bad = ((s - med) / med).abs() > SPIKE_TOL
        if not bad.any():
            break
        s[bad] = np.nan
    n_bad = int(s.isna().sum())
    return s.interpolate(limit_direction="both"), n_bad


def peak_stats(s):
    """Annual maxima and the 1-in-2 (median) and 1-in-5 (80th percentile) peaks."""
    ann = s.groupby(s.index.year).max()
    return ann, float(ann.median()), float(ann.quantile(0.8))


def cooling_degree_hours(base_c=18.0):
    """Annual cooling degree-hours (deg C-h above base), mean over the load-center NSRDB files."""
    per = []
    for d in sorted((ROOT / "data" / "load-data" / "inputs").glob("center-*")):
        parts = [pd.read_csv(f, index_col=0, parse_dates=True)["Temperature"] for f in sorted(d.glob("*.csv"))]
        x = pd.concat(parts); per.append(np.maximum(x - base_c, 0).groupby(x.index.year).sum())
    return pd.concat(per, axis=1).mean(axis=1)


def detrend(s, method="mean-divide"):
    """Remove growth (mean-divide or linear subtract), then scale so the 1-in-2 peak is 1; also returns the trend."""
    if method == "mean-divide":
        means = s.groupby(s.index.year).mean()
        scale = means.shift(1).fillna(means.iloc[0])
        g = s / scale.reindex(s.index.year).to_numpy()
        trend = pd.Series(means.to_numpy(), index=pd.to_datetime(means.index.astype(str)) + pd.Timedelta(days=182))
    elif method == "linear":
        yrs = (s.index - s.index[0]) / pd.Timedelta(days=365.25)
        b = np.polyfit(yrs, s.to_numpy(), 1)
        trend = pd.Series(np.polyval(b, yrs), index=s.index)
        g = s - trend + s.mean()
    elif method == "weather":
        # Annual mean = a + b * year + c * cooling degree-hours, so the growth slope is not credited with hot summers;
        # subtract only the b * year part, as a continuous line.
        means = s.groupby(s.index.year).mean()
        cdh = cooling_degree_hours().reindex(means.index)
        X = np.c_[np.ones(len(means)), means.index - means.index[0], cdh.to_numpy()]
        a, b, c = np.linalg.lstsq(X, means.to_numpy(), rcond=None)[0]
        yrs = (s.index - s.index[0]) / pd.Timedelta(days=365.25)
        trend = pd.Series(a + c * cdh.mean() + b * yrs, index=s.index)
        print(f"weather regression: slope {b:,.0f} MW/yr, {c * 1000:.1f} MW per 1,000 degC-h of annual cooling")
        g = s - trend + s.mean()
    else:
        raise ValueError(method)
    _, p50, _ = peak_stats(g)
    return g / p50, trend


def plot(raw, shape, out, trend=None, method="mean-divide"):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, gray = "#2a78d6", "#eb6834", "0.45"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.2))
    loc = raw.index - pd.Timedelta(hours=LOCAL_UTC_OFFSET_H)
    ann_raw, p50_raw, p80_raw = peak_stats(raw)
    ann, p50, p80 = peak_stats(shape)
    yrs = ann.index

    a = ax[0, 0]
    a.plot(raw.index, raw / 1e3, color=blue, lw=0.3, alpha=0.6)
    m = raw.groupby(raw.index.year).mean()
    a.plot(pd.to_datetime(m.index.astype(str)) + pd.Timedelta(days=182), m / 1e3, "-o", color=orange, ms=4, lw=1.5, label="annual mean")
    if method in ("linear", "weather") and trend is not None:
        a.plot(trend.index, trend / 1e3, color="k", lw=1.2, ls="--", label="fitted trend (subtracted)")
    a.set_title("Raw demand (GW)"); a.legend(frameon=False, loc="upper left")

    a = ax[0, 1]
    a.plot(shape.index, shape, color=blue, lw=0.3, alpha=0.6)
    m = shape.groupby(shape.index.year).mean()
    a.plot(pd.to_datetime(m.index.astype(str)) + pd.Timedelta(days=182), m, "-o", color=orange, ms=4, lw=1.5, label="annual mean")
    a.axhline(1, color=gray, ls="--", lw=1); a.text(shape.index[-1], 0.99, "1-in-2 peak", fontsize=8, color=gray, va="top", ha="right")
    a.set_title(f"Detrended shape, {method} (fraction of 1-in-2 peak)"); a.legend(frameon=False, loc="upper left")

    a = ax[0, 2]
    x = np.arange(len(yrs)); w = 0.38
    a.bar(x - w / 2, ann_raw / p50_raw, w, color=blue, label="raw / its 1-in-2")
    a.bar(x + w / 2, ann, w, color=orange, label="detrended")
    a.axhline(1, color=gray, ls="--", lw=1); a.axhline(p80, color=orange, ls=":", lw=1.2)
    a.text(x[-1] + 0.5, p80, f"1-in-5 = {p80:.3f}", fontsize=8, color=orange, va="bottom", ha="right")
    a.set_xticks(x); a.set_xticklabels(yrs); a.set_ylim(0.8, 1.12); a.set_title("Annual peak / 1-in-2 peak")
    a.legend(frameon=False, loc="lower left", fontsize=8)

    a = ax[1, 0]
    for y in yrs:
        v = np.sort(shape[shape.index.year == y].to_numpy())[::-1]
        a.plot(np.linspace(0, 100, len(v)), v, lw=1, color=blue, alpha=0.25 + 0.75 * (y - yrs[0]) / max(1, yrs[-1] - yrs[0]))
    a.set_xlim(0, 100); a.set_xlabel("% of hours"); a.set_title("Load duration curve by year (light = early)")

    a = ax[1, 1]
    loc_shape = pd.Series(shape.to_numpy(), index=loc)
    for mo, c, lab in ((1, blue, "January"), (4, "#1baf7a", "April"), (7, orange, "July"), (10, "#eda100", "October")):
        d = loc_shape[loc_shape.index.month == mo]
        a.plot(range(24), d.groupby(d.index.hour).mean(), lw=1.5, color=c, label=lab)
    a.set_xticks([0, 6, 12, 18, 23]); a.set_xlabel("hour (Arizona time)"); a.set_title("Mean daily profile by month")
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 2]
    dm = loc_shape.groupby([loc_shape.index.year, loc_shape.index.month]).max().unstack(0)
    for i, y in enumerate(dm.columns):
        a.plot(dm.index, dm[y], lw=1, color=blue, alpha=0.25 + 0.75 * i / max(1, len(dm.columns) - 1))
    a.set_xticks(range(1, 13)); a.set_xlabel("month"); a.set_title("Monthly peak by year (light = early)")
    for row in ax:
        for a in row:
            a.grid(axis="y", color="0.92", lw=0.6)
    fig.suptitle(f"EIA-930 SW demand, detrend = {method}: raw 1-in-2 peak {p50_raw/1e3:.2f} GW, 1-in-5 {p80_raw/1e3:.2f} GW; "
                 f"detrended 1-in-5 / 1-in-2 = {p80:.3f}", fontsize=9, y=0.995)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight"); fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")


COINCIDENT_PEAK_MW = 8191.835957   # RTS-GMLC native coincident system peak (the bus peaks sum to 8550)


def write_load_csv(system_config, scaling):
    """load.csv: each bus's RTS-GMLC share of load x coincident peak x scaling, so shape 1 = scaled coincident peak."""
    g = pd.read_csv(ROOT / "system-config" / "RTS-GMLC" / "load.csv")
    out = g.copy()
    out["Peak MW"] = (g["Peak MW"] / g["Peak MW"].sum() * COINCIDENT_PEAK_MW * scaling).round(6)
    path = ROOT / "system-config" / system_config / "load.csv"
    out.to_csv(path, index=False)
    print(f"{path}: {len(out)} loads, total {out['Peak MW'].sum():,.1f} MW (scaling {scaling:g})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--respondent", default="SW")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--detrend", choices=["mean-divide", "linear", "weather"], default="mean-divide")
    p.add_argument("--tag", default=None, help="suffix for the profile directory and figure name")
    p.add_argument("--no-write", action="store_true", help="diagnostics only; do not write profiles")
    p.add_argument("--write-load-csv", type=float, metavar="SCALING",
                   help="also write system-config/RTS-SFL/load.csv at this multiple of the coincident peak")
    a = p.parse_args()
    if a.write_load_csv:
        write_load_csv("RTS-SFL", a.write_load_csv)
    s, n_bad = read_demand(a.respondent)
    shape, trend = detrend(s, a.detrend)
    means = s.groupby(s.index.year).mean()
    sfx = f"-{a.tag}" if a.tag else ""
    out = ROOT / "data" / "load-data" / "profiles" / f"eia-{a.respondent.lower()}{sfx}"
    if not a.no_write:
        out.mkdir(parents=True, exist_ok=True)
        for y, g in shape.groupby(shape.index.year):
            g.rename("value").rename_axis("index").to_csv(out / f"EIA_load-profile_{y}.csv")
    ann_raw, p50_raw, p80_raw = peak_stats(s)
    ann, p50, p80 = peak_stats(shape)
    print(f"{a.respondent}: {s.index[0]} to {s.index[-1]}, {n_bad} hours interpolated -> {out}")
    print(f"raw 1-in-2 peak {p50_raw:,.0f} MW, 1-in-5 {p80_raw:,.0f} MW (ratio {p80_raw/p50_raw:.3f}); "
          f"detrended 1-in-5 / 1-in-2 = {p80:.3f}")
    rep = pd.DataFrame({"mean_mw": means.round(0), "peak_mw": ann_raw, "shape_max": ann.round(3),
                        "shape_mean": shape.groupby(shape.index.year).mean().round(3), "hours": s.groupby(s.index.year).size()})
    print(rep.to_string())
    if a.plot:
        fig = ROOT / "figures" / f"eia_load_diagnostics_{a.respondent.lower()}{sfx.replace('-', '_')}.pdf"
        plot(s, shape, fig, trend, a.detrend); print(f"wrote {fig}")


if __name__ == "__main__":
    main()
