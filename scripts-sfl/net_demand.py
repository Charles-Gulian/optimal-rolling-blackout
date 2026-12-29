"""
Hourly nodal net demand for the RTS systems from the multi-year NSRDB/WTK profiles.

    net(b, t) = peak_b * load_b(t) - sum over units at b of cap_u * profile_u(t)

Everything is on the UTC clock (the NSRDB and WTK profiles are UTC); the hydro
shapes only exist for RTS-GMLC 2020 on a local clock, so they are shifted to UTC
and reused as a calendar climatology for every year.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts-cvxpy"))
from system import System  # noqa: E402

LOCAL_UTC_OFFSET_H = 7          # Arizona MST; local = UTC - 7
LOCAL_MIDNIGHT_UTC = LOCAL_UTC_OFFSET_H
YEARS = range(2001, 2021)       # window with complete load/solar/wind coverage

# Per-config profile sources. "nsrdb"/"wtk" are per-bus, per-year weather-driven
# profiles; "eia-sw" is one shared EIA-930 load shape for every bus (RTS-SFL); "native" is
# the RTS-GMLC 2020 unit shape reused as a calendar climatology (as hydro always is).
SOURCES = {
    "default": dict(load="nsrdb", solar="nsrdb", wind="wtk", years=YEARS),
    "RTS-SFL": dict(load="eia-sw", solar="native", wind="native", years=range(2019, 2026)),   # mean-divide detrend, demand to Oct 2025
    "RTS-SFL-LIN": dict(load="eia-sw-lin", solar="native", wind="native", years=range(2019, 2026)),   # linear-subtract detrend, full 2025
    "RTS-SFL-LIN-118": dict(load="eia-sw-lin", solar="native", wind="native", years=range(2019, 2026)),   # same, PEAK_SCALING 1.18
    "RTS-SFL-WX": dict(load="eia-sw-wx", solar="native", wind="native", years=range(2019, 2026)),   # weather-regression detrend, PEAK_SCALING 1.20
}


def sources(system_config):
    return SOURCES.get(system_config, SOURCES["default"])


def _read_profile(path):
    s = pd.read_csv(path, index_col=0).squeeze("columns")
    s.index = pd.to_datetime(s.index)
    return s.astype(float)


def _hourly_index(years):
    return pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")


class NetDemand:
    """Builds (hours x buses) net demand in MW for a system config."""

    def __init__(self, system: System, years=None):
        self.system = system
        self.src = sources(system.system_config)
        self.years = list(self.src["years"] if years is None else years)
        self.buses = list(system.nodes.keys())
        self.index = _hourly_index(self.years)
        self.load = self._load_mw()
        self.solar = self._variable_mw("solar")
        self.wind = self._variable_mw("wind")
        self.hydro = self._hydro_mw()
        self.net = self.load - self.solar - self.wind - self.hydro

    # ----- components -----------------------------------------------------
    def _bus_frame(self):
        return pd.DataFrame(0.0, index=self.index, columns=self.buses)

    def _stack_years(self, path_fn):
        parts = [_read_profile(p) for p in (path_fn(y) for y in self.years) if p.exists()]
        return pd.concat(parts).reindex(self.index) if parts else None

    def _load_mw(self):
        df = self._bus_frame()
        base = self.system.base_dir / "load-data" / "profiles"
        shared = None
        if self.src["load"] != "nsrdb":
            shared = self._stack_years(lambda y: base / self.src["load"] / f"EIA_load-profile_{y}.csv")
            if shared is None:
                raise FileNotFoundError(f"no {self.src['load']} load profile under {base}")
        for load in self.system.loads.values():
            bus = load.node_ID
            s = shared if shared is not None else self._stack_years(
                lambda y, b=bus: base / f"bus{b}" / f"NSRDB_load-profile_bus{b}_{y}.csv")
            if s is None:
                raise FileNotFoundError(f"no NSRDB load profile for bus {bus}")
            df[bus] += load.peak_load * s.values
        return df

    def _variable_mw(self, kind):
        if self.src[kind] == "native":
            units = [r for r in self.system.variable_resources.values() if r.resource_type == kind]
            return self._climatology_mw(units, f"{kind}-data")
        df = self._bus_frame()
        if kind == "solar":
            base, stem = self.system.base_dir / "solar-data" / "profiles", "NSRDB_profile_bus{b}_{y}.csv"
        else:
            base, stem = self.system.base_dir / "wind-data" / "profiles", "WTK-LED_profile_bus{b}_{y}.csv"
        cap = {}
        for r in self.system.variable_resources.values():
            if r.resource_type == kind:
                cap[r.node_ID] = cap.get(r.node_ID, 0.0) + r.nameplate_capacity
        for bus, mw in cap.items():
            s = self._stack_years(lambda y, b=bus: base / f"bus{b}" / stem.format(b=b, y=y))
            if s is None:
                raise FileNotFoundError(f"no {kind} profile for bus {bus}")
            df[bus] += mw * s.clip(0.0, 1.0).values
        return df

    def _hydro_mw(self):
        return self._climatology_mw(list(self.system.hydro_resources.values()), "hydro-data")

    def _climatology_mw(self, units, subdir):
        """2020 RTS-GMLC unit shapes (local clock) -> UTC -> (month, day, hour) climatology."""
        df = self._bus_frame()
        base = self.system.base_dir / subdir / "profiles"
        key = pd.MultiIndex.from_arrays([self.index.month, self.index.day, self.index.hour])
        for r in units:
            s = _read_profile(base / f"bus{r.node_ID}" / f"RTS-GMLC_profile_{r.name}_2020.csv")
            s.index = s.index + pd.Timedelta(hours=LOCAL_UTC_OFFSET_H)
            s = s[s.index.year == 2020]
            clim = s.groupby([s.index.month, s.index.day, s.index.hour]).mean()
            shape = clim.reindex(key).to_numpy()
            # Non-leap years have no Feb 29; nothing else is missing.
            shape = np.where(np.isnan(shape), 0.0, shape)
            df[r.node_ID] += r.nameplate_capacity * shape
        return df

    # ----- day windows ----------------------------------------------------
    def days(self, start_hour_utc=LOCAL_MIDNIGHT_UTC, T=24):
        """Window start timestamps (UTC) whose T hours are all present with no missing data."""
        ok = ~self.net.isna().any(axis=1)
        starts = self.index[(self.index.hour == start_hour_utc)]
        return [d for d in starts
                if d + pd.Timedelta(hours=T - 1) <= self.index[-1]
                and ok.loc[d:d + pd.Timedelta(hours=T - 1)].all()]

    def window(self, start, frame=None, T=24):
        """(buses, T) array for one window from `frame` (default: net demand)."""
        frame = self.net if frame is None else frame
        return frame.loc[start:start + pd.Timedelta(hours=T - 1)].to_numpy().T

    def stack(self, starts=None, frame=None, T=24):
        """(n_days, buses, T) array over `starts` (default: every day)."""
        starts = self.days(T=T) if starts is None else starts
        return np.stack([self.window(d, frame, T) for d in starts])


def build(system_config="RTS-ORB-HR", years=None):
    system = System(ROOT / "data", ROOT / "system-config", system_config, forced_outages=False)
    return NetDemand(system, years)


if __name__ == "__main__":
    nd = build(sys.argv[1] if len(sys.argv) > 1 else "RTS-ORB-HR")
    tot = nd.net.sum(axis=1)
    print(f"{len(nd.index)} hours, {len(nd.buses)} buses, {len(nd.days())} days")
    print(f"system net demand: mean {tot.mean():,.0f} MW, max {tot.max():,.0f} MW at {tot.idxmax()}")
    print(f"load peak {nd.load.sum(axis=1).max():,.0f} MW; solar/wind/hydro mean "
          f"{nd.solar.sum(axis=1).mean():,.0f}/{nd.wind.sum(axis=1).mean():,.0f}/{nd.hydro.sum(axis=1).mean():,.0f} MW")
    print(f"buses with negative net demand in some hour: {(nd.net < 0).any().sum()}")
