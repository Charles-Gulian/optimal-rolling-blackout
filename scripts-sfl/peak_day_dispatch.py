"""Dispatch on one test day (default: the peak-load day), truth vs MSE vs UE-MSE, in the System.dispatch_plot style.

    python scripts-sfl/peak_day_dispatch.py [YYYY-MM-DD]
"""

import pathlib
import sys

import numpy as np
import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import SFLData, Scaler  # noqa: E402
from models import load_mlp  # noqa: E402
from net_demand import build as build_nd  # noqa: E402
from netload_opf import build as build_opf  # noqa: E402

ROOT = HERE.parent
CONFIG, PREFIX = "RTS-SFL-WX", "wx"
TRAIN, TEST = (2019, 2020, 2021, 2022), (2023, 2024, 2025)
import os  # noqa: E402
PANELS = [("MSE", os.environ.get("MSE_RUN", f"{PREFIX}_mse_s1")), ("UE-MSE", f"{PREFIX}_costmse_lam50_s1")]   # median-EUE seeds (test_report.py)
TAG = os.environ.get("OUT_TAG", "")   # suffix on the figure file names
STACK = ("solar", "wind", "hydro", "thermal", "storage discharge", "unserved energy")
COLORS = ("gold", "skyblue", "steelblue", "lightgrey", "purple", "red")


def dispatch_frame(opf, net, solar, wind, hydro):
    """System hourly dispatch in the System.dispatch_plot column convention."""
    r = opf.solve(net)
    d = opf.dispatch()
    ren = solar.sum(axis=0) + wind.sum(axis=0)
    keep = 1.0 - d["curtailment"].to_numpy() / np.maximum(ren, 1e-6)
    return pd.DataFrame({"load": (net + solar + wind + hydro).sum(axis=0), "solar": solar.sum(axis=0) * keep,
                         "wind": wind.sum(axis=0) * keep, "hydro": hydro.sum(axis=0), "thermal": d["thermal"],
                         "storage charge": d["storage charge"], "storage discharge": d["storage discharge"],
                         "unserved energy": d["unserved energy"]}), r["ue"].sum()


def main():
    data = SFLData(CONFIG, agg=True, features="centers")
    idx = data.split(TRAIN, TEST, TEST); tr, te = idx["train"], idx["test"]
    xscale, yscale = Scaler(data.X[tr]), Scaler(data.Y[tr])
    true = (data.net[te] + data.ren[te]).sum(axis=1)
    if len(sys.argv) > 1:   # a chosen test day
        k = int(np.where(data.dates[te].normalize() == pd.Timestamp(sys.argv[1]))[0][0]); tag = "_" + sys.argv[1]
    else:                   # the test-block peak-load day
        k = int(np.argmax(true.max(axis=1))); tag = ""
    day = te[k]
    nd, opf = build_nd(CONFIG), build_opf(CONFIG)
    start = nd.days()[day]
    solar, wind, hydro = (nd.window(start, f) for f in (nd.solar, nd.wind, nd.hydro))
    X = torch.tensor(xscale.fwd(data.X[[day]]))

    frames = [("Ground Truth", *dispatch_frame(opf, data.net[day], solar, wind, hydro))]
    for label, run in PANELS:
        m = load_mlp(ROOT / "results" / "sfl" / CONFIG / "runs" / run / "model.pt", data.X.shape[1], data.T)
        with torch.no_grad():
            shape = yscale.inv(m(X).numpy())[0]
        net_hat = data.peak[:, None] * shape[None, :] - data.ren[day]
        frames.append((label, *dispatch_frame(opf, net_hat, solar, wind, hydro)))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    truth, ue_true = frames[0][1], frames[0][2]   # the ground truth is overlaid on each model panel, not a panel of its own
    fig, axes = plt.subplots(len(frames) - 1, 1, figsize=(4.4, 3.0 * (len(frames) - 1)), sharex=True)
    t = np.arange(24)
    for ax, (label, df, ue) in zip(axes, frames[1:]):
        ax.stackplot(t, *[df[c] for c in STACK], labels=STACK, colors=COLORS)
        ax.plot(t, df["load"] + df["storage charge"], color="black", linewidth=1.2, linestyle="--", label="load + storage charge")
        ax.plot(t, df["load"], color="black", linewidth=2.2, label="load (dispatched)")
        ax.plot(t, truth["load"], color="black", linewidth=1.2, linestyle=":", label=f"ground-truth load ({ue_true / 1e3:.1f} GWh UE)")
        ax.set_xlim(0, 23); ax.set_ylim(0, None); ax.set_xticks(np.arange(0, 24, 5)); ax.set_ylabel("MW")
        ax.set_title(f"{label} ({ue / 1e3:.1f} GWh UE)")
    axes[-1].set_xlabel("Time (h)")
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"sfl_test_peak_dispatch_mse_vs_cost{tag}{TAG}.{ext}", bbox_inches="tight", dpi=200)
    print(f"{data.dates[day].date()}: " + ", ".join(f"{lab} {ue / 1e3:.2f} GWh" for lab, _, ue in frames))


if __name__ == "__main__":
    main()
