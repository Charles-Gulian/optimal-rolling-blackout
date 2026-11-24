"""
Storage dispatch on storage-limited days, for beta > 0 and beta < 0.

    python scripts-gurobi/run_storage_dispatch.py --n-workers 7 \
        --out-root results/storage-dispatch

The model is the paper's, unmodified: fair=None, lex cap on, dispatch read
straight off the solution. Only storage-limited days are solved.

Caveat on reading the output. Storage appears only in the constraints of this
model, never in its objective, so once z* is fixed the unserved energy cost is
fixed and every feasible storage trajectory is equally optimal. Measured on
seed021 2020-07-23 with beta<0: two Gurobi seeds gave the same objective to
1e-10 and the same z to 5e-10, but 9,123 vs 5,657 MWh of discharge. The free
direction is a wash cycle that charges and discharges the same energy and
burns the round-trip loss, which is costless when generation is free. Totals
per day therefore carry solver noise; gurobi_seed is recorded so a rerun can
measure how much.
"""

import argparse
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from system import System  # noqa: E402

YEAR = 2020
CONFIG = "RTS-ORB-HR"

_SYSTEMS = {}


def _get_system(threads, mip_gap, time_limit, gseed):
    key = (threads, mip_gap, time_limit, gseed)
    if key not in _SYSTEMS:
        s = System(ROOT / "data", ROOT / "system-config", CONFIG,
                   dynamic_voll=True, fair=None, ue_cap=True)
        s.solver_options = {"Threads": threads, "MIPGap": mip_gap,
                            "TimeLimit": time_limit, "Seed": gseed}
        s.read_timeseries(YEAR)
        s.write_opf()
        _SYSTEMS[key] = s
    return _SYSTEMS[key]


def run_task(seed, days, out_root, force, threads, mip_gap, time_limit, gseed):
    """One (beta, seed): every storage-limited day for that seed."""
    rows, n_bad = [], 0
    out_dirs = {}
    for beta in (12000.0, -12000.0):
        d = pathlib.Path(out_root) / CONFIG / f"beta={beta:g}" / f"seed{seed:03d}"
        out_dirs[beta] = d
    if all((d / "results.csv").exists() for d in out_dirs.values()) and not force:
        return (seed, "skip", 0.0, 0, 0)

    t_task = time.time()
    s = _get_system(threads, mip_gap, time_limit, gseed)
    s.scenario_seed = seed
    for r in s.resources.values():
        r.get_outage_profile(YEAR, seed)

    for beta in (12000.0, -12000.0):
        s.set_beta(beta)
        sched = out_dirs[beta] / "schedules"
        sched.mkdir(parents=True, exist_ok=True)
        brows = []
        for date, ue_static in days:
            t0 = time.time()
            s.set_ue_cap(ue_static)
            try:
                s.solve_opf(pd.Timestamp(date))
                st1 = int(s.model.Status)
                obj1 = float(s.model.ObjVal)
                gap1 = float(s.model.MIPGap)
            except Exception as exc:                              # noqa: BLE001
                brows.append({"beta": beta, "scenario_seed": seed, "date": date,
                              "status": int(s.model.Status),
                              "error": repr(exc)[:200]})
                n_bad += 1
                continue
            ue = s.unserved_energy_profile
            shed = s.load_shed_profile
            df = s.dispatch_results
            stamp = pd.Timestamp(date).strftime("%Y-%m-%d")
            df.to_csv(sched / f"dispatch_{stamp}.csv")
            shed.to_csv(sched / f"shed_{stamp}.csv")
            ue.to_csv(sched / f"ue_{stamp}.csv")
            brows.append({
                "beta": beta, "scenario_seed": seed, "date": date,
                "status": st1, "ue_cost": obj1, "mip_gap": gap1,
                "gurobi_seed": gseed,
                "unserved_energy": float(ue.values.sum()),
                "solve_s": time.time() - t0})
        pd.DataFrame(brows).to_csv(out_dirs[beta] / "results.csv", index=False)
        rows += brows
    return (seed, "ok", time.time() - t_task, len(days) * 2, n_bad)


def build_tasks(seeds=None):
    scr = pd.read_csv(ROOT / "results" / CONFIG / "simulation_results_100yrs.csv",
                      parse_dates=["date"])
    scr = scr[(scr.total_ue > 1e-2) & (scr.event_type == "storage-limited")]
    if seeds is not None:
        scr = scr[scr.scenario_seed.isin(seeds)]
    return [(int(sd), sorted(zip(g.date, g.total_ue)))
            for sd, g in scr.groupby("scenario_seed")]


def collect(out_root):
    parts = sorted(pathlib.Path(out_root).glob("*/*/seed*/results.csv"))
    frames = [pd.read_csv(p, parse_dates=["date"]) for p in parts]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main(n_workers, out_root, force, seeds, threads, mip_gap, time_limit, gseed):
    out_root = pathlib.Path(out_root)
    tasks = build_tasks(seeds)
    n_days = sum(len(d) for _, d in tasks)
    print(f"{len(tasks)} seeds, {n_days} storage-limited days x 2 betas = "
          f"{2*n_days} solves on {n_workers} workers\n  -> {out_root}\n", flush=True)
    t0, done, bad = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(run_task, sd, d, str(out_root), force, threads,
                          mip_gap, time_limit, gseed): sd for sd, d in tasks}
        for f in as_completed(futs):
            done += 1
            try:
                sd, status, secs, n, nb = f.result()
            except Exception as exc:                              # noqa: BLE001
                print(f"  [{done}/{len(tasks)}] FAILED seed{futs[f]:03d}: {exc!r}",
                      flush=True)
                continue
            bad += nb
            flag = f"  ({nb} bad)" if nb else ""
            print(f"  [{done}/{len(tasks)}] seed{sd:03d}: {status} "
                  f"{n} solves [{secs:.0f}s]{flag}", flush=True)
    df = collect(out_root)
    if len(df):
        df.to_csv(out_root / "storage_dispatch.csv", index=False)
    print(f"\n{done}/{len(tasks)} seeds, {bad} bad, "
          f"{(time.time()-t0)/60:.1f} min wall clock")
    print(f"collected {len(df)} rows -> {out_root / 'storage_dispatch.csv'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-workers", type=int, default=7)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out-root", default=str(ROOT / "results" / "storage-dispatch"))
    p.add_argument("--force", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--mip-gap", type=float, default=1e-4)
    p.add_argument("--time-limit", type=float, default=1800.0)
    p.add_argument("--gurobi-seed", type=int, default=0)
    a = p.parse_args()
    main(a.n_workers, a.out_root, a.force, a.seeds, a.threads, a.mip_gap,
         a.time_limit, a.gurobi_seed)
