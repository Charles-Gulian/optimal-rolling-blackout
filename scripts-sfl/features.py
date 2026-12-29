"""
Weather features in the same day windows as the labels.

    python scripts-sfl/features.py [RTS-ORB-HR]

Writes results/sfl/<config>/features.npz:
    nsrdb   (n_days, n_buses, 7, 24)   GHI, DNI, DHI, Temperature, Wind Speed, RH, Albedo (UTC)
    wtk     (n_days, 4, 2, 24)         100 m wind speed and direction at the wind buses
    centers (n_days, n_centers, 7, 24) the same NSRDB variables at the load centers (center_names)
    doy     (n_days,)                  day of year of the local date
    dates, buses, wtk_buses, nsrdb_vars
"""

import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from net_demand import _read_profile, LOCAL_UTC_OFFSET_H  # noqa: E402

ROOT = HERE.parent
NSRDB_VARS = ["GHI", "DNI", "DHI", "Temperature", "Wind Speed", "Relative Humidity", "Surface Albedo"]
WTK_VARS = ["wind speed at 100m (m/s)", "wind direction at 100m (deg)"]


def _read_inputs(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df.astype(float)


def _stack(paths, cols, index):
    parts = [_read_inputs(p)[cols] for p in paths if p.exists()]
    return pd.concat(parts).reindex(index)


def main(system_config="RTS-ORB-HR"):
    out = ROOT / "results" / "sfl" / system_config
    lab = np.load(out / "labels.npz")
    dates = pd.to_datetime(lab["dates"])
    buses = [int(b) for b in lab["buses"]]
    years = range(dates[0].year, dates[-1].year + 1)
    index = pd.date_range(dates[0], dates[-1] + pd.Timedelta(hours=23), freq="h")
    n = len(dates)

    nsrdb = np.zeros((n, len(buses), len(NSRDB_VARS), 24), dtype=np.float32)
    for j, bus in enumerate(buses):
        d = ROOT / "data" / "load-data" / "inputs" / f"bus{bus}"
        df = _stack([d / f"NSRDB_weather-inputs_bus{bus}_{y}.csv" for y in years], NSRDB_VARS, index)
        arr = df.to_numpy().reshape(n, 24, len(NSRDB_VARS))     # windows are contiguous 24 h blocks
        nsrdb[:, j] = arr.transpose(0, 2, 1)

    wtk_dirs = sorted((ROOT / "data" / "wind-data" / "inputs").glob("bus*"))
    wtk_buses = [int(p.name[3:]) for p in wtk_dirs]
    wtk = np.zeros((n, len(wtk_buses), len(WTK_VARS), 24), dtype=np.float32)
    for j, (bus, d) in enumerate(zip(wtk_buses, wtk_dirs)):
        df = _stack([d / f"WTK-LED_weather-inputs_bus{bus}_{y}.csv" for y in years], WTK_VARS, index)
        wtk[:, j] = df.to_numpy().reshape(n, 24, len(WTK_VARS)).transpose(0, 2, 1)

    # Load-center weather (data/load-data/inputs/center-*/), for system-wide load forecasting.
    cdirs = sorted((ROOT / "data" / "load-data" / "inputs").glob("center-*"))
    centers = np.zeros((n, len(cdirs), len(NSRDB_VARS), 24), dtype=np.float32)
    for j, d in enumerate(cdirs):
        name = d.name[len("center-"):]
        df = _stack([d / f"NSRDB_weather-inputs_{name}_{y}.csv" for y in years], NSRDB_VARS, index)
        centers[:, j] = df.to_numpy().reshape(n, 24, len(NSRDB_VARS)).transpose(0, 2, 1)
    center_names = np.array([d.name[len("center-"):] for d in cdirs])

    n_wtk_nan = int(np.isnan(wtk).sum())
    if n_wtk_nan:
        # WTK-LED ends in 2020; configs with fixed native wind (RTS-SFL) never read these columns.
        print(f"wtk: {n_wtk_nan} NaN values (years without WTK inputs) set to 0")
        wtk = np.nan_to_num(wtk)
    local = dates - pd.Timedelta(hours=LOCAL_UTC_OFFSET_H)
    np.savez_compressed(out / "features.npz", nsrdb=nsrdb, wtk=wtk, centers=centers, center_names=center_names,
                        doy=local.dayofyear.to_numpy(), dates=lab["dates"], buses=np.array(buses),
                        wtk_buses=np.array(wtk_buses), nsrdb_vars=np.array(NSRDB_VARS))
    print(f"nsrdb {nsrdb.shape} NaNs {int(np.isnan(nsrdb).sum())}; wtk {wtk.shape} NaNs {int(np.isnan(wtk).sum())}; "
          f"centers {centers.shape} {list(center_names)} NaNs {int(np.isnan(centers).sum())}")
    print(f"wrote {out / 'features.npz'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RTS-ORB-HR")
