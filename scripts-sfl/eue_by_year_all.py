"""Simulated unserved energy by year, 2019-2025, for the paper arms; train years drawn transparent, truth as a bar-wide line.

    python scripts-sfl/eue_by_year_all.py simulate <run_name>   # writes runs/<run>/train_days_final.csv (one LP per train day)
    python scripts-sfl/eue_by_year_all.py plot                  # figures/sfl_eue_by_year_all_paper.pdf
"""

import glob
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
CONFIG = "RTS-SFL-WX"
RUNS = ROOT / "results" / "sfl" / CONFIG / "runs"
ARMS = [("MSE", "wx_mse_ft10"), ("DW-MSE", "wx_dual_lam50_ft10"), ("UE-MSE", "wx_costmse_lam50")]
TRAIN, TEST = (2019, 2020, 2021, 2022), (2023, 2024, 2025)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED = "#0b0b0b", "#52514e"


def load_data():
    data = SFLData(CONFIG, agg=True, features="centers")
    idx = data.split(TRAIN, TEST, TEST)
    return data, idx["train"], idx["test"]


def simulate(run):
    """Per-day simulated UE on the training days from a run's final weights."""
    data, tr, te = load_data()
    xscale, yscale = Scaler(data.X[tr]), Scaler(data.Y[tr])
    m = load_mlp(RUNS / run / "model.pt", data.X.shape[1], data.T)
    with torch.no_grad():
        shape = yscale.inv(m(torch.tensor(xscale.fwd(data.X[tr]))).numpy())
    opf = build_opf(CONFIG); true_ue = np.load(ROOT / "results" / "sfl" / CONFIG / "labels.npz")["ue"].sum(axis=(1, 2))
    rows = []
    for k, day in enumerate(tr):
        net_hat = data.peak[:, None] * shape[k][None, :] - data.ren[day]
        rows.append({"date": data.dates[day].date(), "year": data.years[day], "true_ue": true_ue[day], "pred_ue": opf.solve(net_hat)["ue"].sum()})
    pd.DataFrame(rows).to_csv(RUNS / run / "train_days_final.csv", index=False); print(f"wrote {run}/train_days_final.csv")


def plot():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for label, pre in ARMS:
        for run in sorted(glob.glob(str(RUNS / f"{pre}_s[0-9]"))):
            run = pathlib.Path(run)
            d = pd.concat([pd.read_csv(run / "train_days_final.csv"), pd.read_csv(run / "test_days_final.csv")])
            for y, g in d.groupby("year"):
                rows.append({"model": label, "seed": run.name[-1], "year": y, "eue": g.pred_ue.sum() / 1e3, "true": g.true_ue.sum() / 1e3})
    ey = pd.DataFrame(rows); years = sorted(ey.year.unique())
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    w = 0.26; x = np.arange(len(years)); off = (np.arange(len(ARMS)) - (len(ARMS) - 1) / 2) * w
    for k, (label, _) in enumerate(ARMS):
        g = ey[ey.model == label].groupby("year").eue.agg(["mean", "min", "max"]).reindex(years)
        for i, y in enumerate(years):
            a = 0.4 if y in TRAIN else 1.0
            ax.bar(x[i] + off[k], g["mean"][y], w * 0.9, color=SERIES[k], alpha=a, zorder=2, label=label if y == TEST[0] else None)
            ax.vlines(x[i] + off[k], g["min"][y], g["max"][y], color=INK, lw=0.8, alpha=a, zorder=3)
    tv = ey[ey.model == ARMS[0][0]].groupby("year").true.first().reindex(years)
    for i, y in enumerate(years):
        ax.hlines(tv[y], x[i] - 1.5 * w, x[i] + 1.5 * w, color=INK, lw=1.6, zorder=4, label="True" if i == 0 else None)
    ax.axvline(len(TRAIN) - 0.5, color=MUTED, lw=0.8, ls="--")
    ax.text(len(TRAIN) / 2 - 0.5, ax.get_ylim()[1] * 0.97, "train", ha="center", va="top", color=MUTED)
    ax.text(len(TRAIN) + len(TEST) / 2 - 0.5, ax.get_ylim()[1] * 0.97, "test", ha="center", va="top", color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(years); ax.set_ylabel("Annual Unserved Energy (GWh)")
    ax.grid(axis="y", color="0.92", lw=0.6, zorder=0); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"sfl_eue_by_year_all_paper.{ext}", dpi=200, bbox_inches="tight")
    print(ey.groupby(["year", "model"], sort=False)[["eue", "true"]].mean().round(1).to_string())


if __name__ == "__main__":
    simulate(sys.argv[2]) if sys.argv[1] == "simulate" else plot()
