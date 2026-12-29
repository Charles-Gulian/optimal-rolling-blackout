"""Test-block report for the frozen arms: load MAE, top-100-hour bias, EUE by year, peak-day dispatch."""

import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import SFLData, Scaler  # noqa: E402
from models import load_mlp  # noqa: E402
from netload_opf import build as build_opf  # noqa: E402

ROOT = HERE.parent
CONFIG = sys.argv[1] if len(sys.argv) > 1 else "RTS-SFL-WX"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "wx"
ARMS = [("MSE", f"{PREFIX}_mse"), ("Dual-weighted", f"{PREFIX}_dual_lam50"), ("Cost fine-tune", f"{PREFIX}_costmse_lam50")]
if len(sys.argv) > 3:   # override the run prefixes, e.g. wx_mse_ft10,wx_dual_lam50_ft10,wx_costmse_lam50
    ARMS = [(lab, run) for (lab, _), run in zip(ARMS, sys.argv[3].split(","))]
TAG = sys.argv[4] if len(sys.argv) > 4 else ""   # suffix on every output file
TRAIN, TEST = (2019, 2020, 2021, 2022), (2023, 2024, 2025)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
INK, MUTED = "#0b0b0b", "#52514e"
FUEL = {"Nuclear": "Nuclear", "Coal": "Coal", "NG": "Gas", "Oil": "Oil"}


def predict_load(run, data, X, yscale):
    """(n, 24) system load in MW from a saved agg model."""
    m = load_mlp(run / "model.pt", data.X.shape[1], data.T)
    with torch.no_grad():
        return data.peak.sum() * yscale.inv(m(X).numpy())


def dispatch_by_fuel(opf, net, ren_day, fuel_of):
    """Hourly supply stack (MW) for one day's net load."""
    r = opf.solve(net)
    p = pd.DataFrame(opf.p.value.T, columns=opf.thermal)
    out = p.T.groupby(p.columns.map(fuel_of)).sum().T
    out["Renewables"] = ren_day.sum(axis=0) - opf.curt.value.sum(axis=0)
    out["Storage discharge"] = opf.dis.value.sum(axis=0)
    out["Unserved"] = opf.u.value.sum(axis=0)
    return out, r["ue"].sum()


def main():
    data = SFLData(CONFIG, agg=True, features="centers")
    idx = data.split(TRAIN, TEST, TEST)
    tr, te = idx["train"], idx["test"]
    xscale, yscale = Scaler(data.X[tr]), Scaler(data.Y[tr])
    X = torch.tensor(xscale.fwd(data.X[te]))
    true = (data.net[te] + data.ren[te]).sum(axis=1)
    years = data.years[te]
    top100 = np.argsort(true.ravel())[-100:]
    runs_dir = ROOT / "results" / "sfl" / CONFIG / "runs"

    rows, eue_rows, preds = [], [], {}
    for label, prefix in ARMS:
        for run in sorted(glob.glob(str(runs_dir / f"{prefix}_s[0-9]"))):
            run = pathlib.Path(run); seed = int(run.name[-1])
            pred = predict_load(run, data, X, yscale); preds[(label, seed)] = pred
            e = pred - true
            days = pd.read_csv(run / "test_days_final.csv")
            rows.append({"model": label, "seed": seed, "load_mae_mw": np.abs(e).mean(), "load_rmse_mw": np.sqrt((e ** 2).mean()),
                         "top100_bias_mw": e.ravel()[top100].mean(), "top100_mae_mw": np.abs(e.ravel()[top100]).mean(),
                         "eue_gwh": days.pred_ue.sum() / 1e3})
            for y, g in days.groupby("year"):
                eue_rows.append({"model": label, "seed": seed, "year": y, "eue_gwh": g.pred_ue.sum() / 1e3, "true_gwh": g.true_ue.sum() / 1e3})
    df, ey = pd.DataFrame(rows), pd.DataFrame(eue_rows)
    summary = df.groupby("model", sort=False).agg(load_mae_mw=("load_mae_mw", "mean"), load_rmse_mw=("load_rmse_mw", "mean"),
                                                  top100_bias_mw=("top100_bias_mw", "mean"), top100_mae_mw=("top100_mae_mw", "mean"),
                                                  eue_gwh=("eue_gwh", "mean"), eue_lo=("eue_gwh", "min"), eue_hi=("eue_gwh", "max"))
    one = ey[(ey.seed == 0) & (ey.model == ARMS[0][0])]   # true EUE is the same in every run
    summary.loc["True", "eue_gwh"] = one.true_gwh.sum()
    out = ROOT / "results" / "sfl" / CONFIG
    summary.round(1).to_csv(out / f"test_report{TAG}.csv"); df.round(2).to_csv(out / f"test_report_seeds{TAG}.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"test block {TEST}, true top-100 hour load {true.ravel()[top100].mean():,.0f} MW mean, max {true.max():,.0f} MW")
    print(summary.round(1).to_string())
    by_year = ey.groupby(["year", "model"], sort=False).eue_gwh.agg(["mean", "min", "max"]).round(1)
    print(by_year.to_string())

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

    # EUE by year: true as a gray bar, the four arms beside it, seed range as a thin whisker.
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    labels = [a[0] for a in ARMS]; w = 0.2; x = np.arange(len(TEST)); off = (np.arange(len(labels) + 1) - len(labels) / 2) * w
    tv = one.groupby("year").true_gwh.sum().reindex(TEST)
    ax.bar(x + off[0], tv, w * 0.9, color="#c3c2b7", label="True", zorder=2)
    for k, lab in enumerate(labels):
        g = ey[ey.model == lab].groupby("year").eue_gwh.agg(["mean", "min", "max"]).reindex(TEST)
        ax.bar(x + off[k + 1], g["mean"], w * 0.9, color=SERIES[k], label=lab, zorder=2)
        ax.vlines(x + off[k + 1], g["min"], g["max"], color=INK, lw=0.8, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(TEST); ax.set_ylabel("Expected unserved energy (GWh)")
    ax.grid(axis="y", color="0.92", lw=0.6, zorder=0); ax.legend(frameon=False, fontsize=8, ncol=1)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / f"sfl_test_eue_by_year{TAG}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"sfl_test_eue_by_year{TAG}.png", dpi=200, bbox_inches="tight")

    # Peak-day dispatch: the test day with the highest true system load; median-EUE seed per arm.
    opf = build_opf(CONFIG)
    gen = pd.read_csv(ROOT / "system-config" / CONFIG / "gen.csv").set_index("GEN UID")
    fuel_of = lambda u: FUEL.get(gen.loc[u, "Fuel"], gen.loc[u, "Fuel"])
    k = int(np.argmax(true.max(axis=1))); day = te[k]
    date = data.dates[day].date(); ren_day = data.ren[day]
    panels = [("True load", data.net[day])]
    for label, _ in ARMS:
        seeds = df[df.model == label].sort_values("eue_gwh"); seed = int(seeds.iloc[len(seeds) // 2].seed)
        net_hat = data.peak[:, None] * (preds[(label, seed)][k] / data.peak.sum())[None, :] - ren_day
        panels.append((f"{label} (seed {seed})", net_hat))
    order = ["Nuclear", "Coal", "Gas", "Renewables", "Storage discharge", "Oil", "Unserved"]
    colors = dict(zip(order, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#3d3d3a"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 3.4), sharey=True)
    h = np.arange(24)
    for ax, (title, net) in zip(axes, panels):
        st, ue = dispatch_by_fuel(opf, net, ren_day, fuel_of)
        st = st.reindex(columns=order, fill_value=0.0)
        polys = ax.stackplot(h, [st[c] for c in order], colors=[colors[c] for c in order], labels=order, lw=0)
        polys[-1].set_hatch("////"); polys[-1].set_edgecolor("white")   # unserved energy also textured
        ax.plot(h, true[k], color=INK, lw=1.4, label="True load")
        if not title.startswith("True"):
            ax.plot(h, (net + ren_day).sum(axis=0), color=INK, lw=1.2, ls="--", label="Predicted load")
        ax.set_title(f"{title}\nUE {ue / 1e3:.1f} GWh", fontsize=9); ax.set_xlim(0, 23); ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("hour (local)"); ax.grid(axis="y", color="0.92", lw=0.6)
    axes[0].set_ylabel("MW")
    hd, lb = axes[-1].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=len(lb), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Dispatch on the test-block peak day, {date}", fontsize=10)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / f"sfl_test_peak_dispatch{TAG}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"sfl_test_peak_dispatch{TAG}.png", dpi=200, bbox_inches="tight")
    print(f"peak day {date}; wrote figures/sfl_test_eue_by_year{TAG}.pdf, figures/sfl_test_peak_dispatch{TAG}.pdf, {out / f'test_report{TAG}.csv'}")


if __name__ == "__main__":
    main()
