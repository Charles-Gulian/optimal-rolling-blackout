"""Single-column stacked bar of the RTS-SFL-WX fleet with the modified and native coincident peaks (PES-paper style).

    python scripts-sfl/system_makeup.py [config]
"""

import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = sys.argv[1] if len(sys.argv) > 1 else "RTS-SFL-WX"
NATIVE_PEAK = 8191.835957   # RTS-GMLC coincident peak (eia_load.COINCIDENT_PEAK_MW)
GEN_COLS = ["Nuclear", "Coal", "Oil", "Natural Gas", "Hydro", "Wind", "Solar", "Storage"]
COLORS = {"Nuclear": "navajowhite", "Coal": "dimgrey", "Oil": "black", "Natural Gas": "lightgrey", "Hydro": "steelblue",
          "Wind": "skyblue", "Solar": "gold", "Storage": "purple"}
FUEL = {"NG": "Natural Gas"}


def fleet(config):
    """Nameplate MW by fuel category (synchronous condensers excluded)."""
    g = pd.read_csv(ROOT / "system-config" / config / "gen.csv")
    g = g[g["Fuel"] != "Sync_Cond"]
    return g.groupby(g["Fuel"].map(lambda f: FUEL.get(f, f)))["PMax MW"].sum().reindex(GEN_COLS).fillna(0.0)


def main():
    cap = fleet(CONFIG)
    peak = pd.read_csv(ROOT / "system-config" / CONFIG / "load.csv")["Peak MW"].sum()   # shape 1 = scaled coincident peak
    rc = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(3.5, 2.3), layout="constrained")
        bottom = 0.0
        for gen in GEN_COLS:
            ax.bar([0], [cap[gen]], bottom=bottom, label=gen, color=COLORS[gen], width=0.5, edgecolor="white", linewidth=0.3)
            bottom += cap[gen]
        for y, ls, lab in [(peak, "--", f"1-in-2 peak ({peak / 1e3:.2f} GW)"), (NATIVE_PEAK, ":", f"RTS-GMLC peak ({NATIVE_PEAK / 1e3:.2f} GW)")]:
            ax.plot([-0.3, 0.3], [y, y], linewidth=1.4, linestyle=ls, color="black", label=lab)
        ax.set_ylabel("Coincident Peak /\nInstalled Capacity (MW)")
        ax.set_xticks([0], [CONFIG]); ax.set_xlim(-0.6, 0.6); ax.set_ylim(0, 16000)
        ax.grid(axis="y", alpha=0.3, linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(length=2.5, width=0.7, pad=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles[::-1], labels[::-1], loc="outside right center", frameon=False, handlelength=1.1, handleheight=0.9,
                   handletextpad=0.4, labelspacing=0.3, borderpad=0.0)
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
        for ext in ("pdf", "png"):
            fig.savefig(ROOT / "figures" / f"sfl_system_makeup.{ext}", dpi=350)
    print(cap.round(0).to_string()); print(f"total {cap.sum():,.0f} MW; 1-in-2 peak {peak:,.0f} MW = {peak / NATIVE_PEAK:.2f} x native {NATIVE_PEAK:,.0f} MW")


if __name__ == "__main__":
    main()
