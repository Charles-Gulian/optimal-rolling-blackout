"""Hourly system demand 2019-2025 coloured by the train/test split (RTS-SFL-WX labels).

    python scripts-sfl/load_split_figure.py [font_pt] [out_suffix]
"""

import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
FONT = float(sys.argv[1]) if len(sys.argv) > 1 else 9
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
MUTED, BLUE, ORANGE = "#52514e", "#2a78d6", "#eb6834"
TRAIN, TEST = (2019, 2020, 2021, 2022), (2023, 2024, 2025)


def main():
    l = np.load(ROOT / "results" / "sfl" / "RTS-SFL-WX" / "labels.npz")
    days = pd.to_datetime(l["dates"]) - pd.Timedelta(hours=7)   # UTC -> local
    load = (l["net"] + l["ren"]).sum(axis=1)                      # (days, 24) MW
    idx = (days.to_numpy()[:, None] + np.arange(24) * np.timedelta64(1, "h")).ravel()
    s = pd.Series(load.ravel(), index=idx)
    plt.rcParams.update({"font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    for yrs, c, lab in ((TRAIN, BLUE, "train (2019–2022)"), (TEST, ORANGE, "test (2023–2025)")):
        m = np.isin(s.index.year, yrs); ax.plot(s.index[m], s[m], color=c, lw=0.3, label=lab)
    ax.axvline(pd.Timestamp("2023-01-01"), color=MUTED, lw=0.8, ls="--")
    ax.set_ylabel("Demand (MW)"); ax.set_ylim(2000, 10500); ax.grid(axis="y", color="0.92", lw=0.6)
    # Legend styled like system_makeup.py: one point smaller than the axes text, short handles, no frame.
    leg = ax.legend(frameon=False, fontsize=FONT - 1, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.1,
                    handletextpad=0.4, columnspacing=0.8, borderpad=0.0, borderaxespad=0.2)
    for h in leg.get_lines():
        h.set_linewidth(1.4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"sfl_load_timeseries_split{TAG}.{ext}", bbox_inches="tight", dpi=200)
    print(f"wrote figures/sfl_load_timeseries_split{TAG}.pdf at {FONT:g} pt")


if __name__ == "__main__":
    main()
