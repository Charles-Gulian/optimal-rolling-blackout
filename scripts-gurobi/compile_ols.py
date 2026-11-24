"""Compile the beta x fairness OLS results for one config into bound intervals.

    python scripts-gurobi/compile_ols.py RTS-ORB-HR

A status-9 cost is an incumbent, so every dollar figure is reported as an
interval [cost (1 - mip_gap), cost]; status 2 collapses it to a point.
"""
import sys
import pandas as pd

RESULTS = "results/ols/beta-exp/ols_results.csv"
N_REP = 100      # replicate-years behind the screen
VOLL = 2.2e4     # static VoLL, $/MWh
REL_TOL = 1e-9   # costs are ~1e8, so comparisons must be relative


def load(config):
    """Read one config's rows, tagged by cell, with per-day cost bounds."""
    d = pd.read_csv(RESULTS, parse_dates=["date"])
    d = d[d.config == config].copy()
    d["cell"] = ("beta=" + d.beta.astype(int).astype(str)
                 + " fair=" + d.fair.fillna(0).map({0: "none", 1.0: "1"}))
    d["ub"] = d.cost
    d["lb"] = d.cost * (1.0 - d.mip_gap.fillna(0.0))
    return d


def cell_table(d):
    """Per-cell annualised energy, cost interval, effective VoLL and effort."""
    rows = []
    for cell, g in d[d.gurobi_status != 4].groupby("cell"):
        st = d[d.cell == cell].gurobi_status.value_counts()
        rows.append({
            "cell": cell, "days": len(g),
            "opt": int(st.get(2, 0)), "tlim": int(st.get(9, 0)),
            "infeas": int(st.get(4, 0)),
            "EUE_MWh_yr": g.unserved_energy.sum() / N_REP,
            "cost_lb_M_yr": g.lb.sum() / N_REP / 1e6,
            "cost_ub_M_yr": g.ub.sum() / N_REP / 1e6,
            "effVoLL_lb": g.lb.sum() / g.unserved_energy.sum(),
            "effVoLL_ub": g.ub.sum() / g.unserved_energy.sum(),
            "med_gap_pct": 100 * g.mip_gap.median(),
            "max_gap_pct": 100 * g.mip_gap.max(),
            "cpu_h": g.solve_s.sum() / 3600,
        })
    return pd.DataFrame(rows).set_index("cell")


def fairness_cost(d):
    """Paired cost of fairness per beta, as a rigorous interval."""
    rows = []
    for beta in sorted(d.beta.unique()):
        b = d[d.beta == beta]
        free = b[b.fair.isna()].set_index(["scenario_seed", "date"])
        fair = b[(b.fair == 1.0) & (b.gurobi_status != 4)
                 ].set_index(["scenario_seed", "date"])
        c = free.index.intersection(fair.index)
        f0, f1 = free.loc[c], fair.loc[c]
        # optimum_free <= optimum_fair (fair is nested inside free), so the
        # rigorous interval on the gap is [lb_fair - ub_free, ub_fair - lb_free].
        lo = (f1.lb - f0.ub).sum() / N_REP / 1e6
        hi = (f1.ub - f0.lb).sum() / N_REP / 1e6
        rel = ((f1.cost - f0.cost) / f0.cost).min()
        rows.append({
            "beta": int(beta), "common_days": len(c),
            "free_lb_M_yr": f0.lb.sum() / N_REP / 1e6,
            "free_ub_M_yr": f0.ub.sum() / N_REP / 1e6,
            "fair_lb_M_yr": f1.lb.sum() / N_REP / 1e6,
            "fair_ub_M_yr": f1.ub.sum() / N_REP / 1e6,
            "gap_lo_M_yr": lo, "gap_hi_M_yr": hi,
            "extra_UE_MWh_yr": (f1.unserved_energy
                                - f0.unserved_energy).sum() / N_REP,
            "worst_nesting_rel": rel,
            "nesting_ok": bool(rel > -REL_TOL),
        })
    t = pd.DataFrame(rows).set_index("beta")
    t["gap_lo_pct"] = 100 * t.gap_lo_M_yr / t.free_ub_M_yr
    t["gap_hi_pct"] = 100 * t.gap_hi_M_yr / t.free_lb_M_yr
    return t


def main(config):
    d = load(config)
    pd.set_option("display.width", 220, "display.max_columns", 60)
    cells, fairc = cell_table(d), fairness_cost(d)

    print(f"=== {config}: per cell, annualised over {N_REP} replicate-years ===")
    print(cells.round(3).to_string())
    print(f"\n=== cost of fairness, paired on common days ===")
    print(fairc.round(4).to_string())

    r = (d[d.gurobi_status != 4].unserved_energy
         / d[d.gurobi_status != 4].ue_static)
    print(f"\nlex cap  UE/ue_static: mean {r.mean():.6f} max {r.max():.6f}"
          f"  days >1.001: {(r > 1.001).sum()} of {len(r)}")
    inf = d[d.gurobi_status == 4]
    print(f"infeasible days: {len(inf)}  "
          f"({inf.date.dt.strftime('%Y-%m-%d').nunique()} distinct dates)")

    out = f"results/ols/beta-exp/summary_{config}.csv"
    cells.to_csv(out)
    print(f"\n-> {out}")
    return cells, fairc


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RTS-ORB-HR")
