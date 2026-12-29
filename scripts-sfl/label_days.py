"""
Solve the net-demand OPF on every day window and store the simulation labels.

    python scripts-sfl/label_days.py [RTS-ORB-HR]

Writes results/sfl/<config>/labels.npz with per-day cost, gen_cost, ue_cost,
total UE, and the (buses, T) net demand, renewables, unserved energy, and duals arrays.
"""

import pathlib
import sys
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from net_demand import build as build_nd  # noqa: E402
from netload_opf import build as build_opf  # noqa: E402

ROOT = HERE.parent


def main(system_config="RTS-ORB-HR"):
    nd = build_nd(system_config)
    opf = build_opf(system_config)
    days = nd.days()
    n, nb = len(days), len(nd.buses)

    net = np.zeros((n, nb, 24), dtype=np.float32)
    ren = np.zeros((n, nb, 24), dtype=np.float32)      # solar + wind + hydro, so load = net + ren
    renew = nd.solar + nd.wind + nd.hydro
    ue = np.zeros((n, nb, 24), dtype=np.float32)
    duals = np.zeros((n, nb, 24), dtype=np.float32)
    cost = np.zeros(n); gen_cost = np.zeros(n); ue_cost = np.zeros(n); curtail = np.zeros(n)

    t0 = time.perf_counter()
    for k, day in enumerate(days):
        d = nd.window(day)
        r = opf.solve(d)
        net[k], ue[k], duals[k], ren[k] = d, r["ue"], r["duals"], nd.window(day, renew)
        cost[k], gen_cost[k], ue_cost[k], curtail[k] = r["cost"], r["gen_cost"], r["ue_cost"], r["curtail"].sum()
        if (k + 1) % 365 == 0 or k + 1 == n:
            print(f"{k+1:5d}/{n} days, {(time.perf_counter()-t0)/(k+1)*1e3:.0f} ms/day, "
                  f"shedding days so far {(ue_cost > 0).sum() - (ue_cost[k+1:] > 0).sum()}", flush=True)

    out = ROOT / "results" / "sfl" / system_config
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "labels.npz", dates=np.array([str(d) for d in days]),
                        buses=np.array(nd.buses), net=net, ren=ren, ue=ue, duals=duals, objective=opf.objective,
                        cost=cost, gen_cost=gen_cost, ue_cost=ue_cost, curtail=curtail)
    df = pd.DataFrame({"date": days, "cost": cost, "gen_cost": gen_cost, "ue_cost": ue_cost,
                       "total_ue": ue.sum(axis=(1, 2)), "curtail": curtail})
    df.to_csv(out / "daily.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RTS-ORB-HR")
