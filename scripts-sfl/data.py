"""Features, net-load targets, and labels for one system config, split by year."""

import pathlib

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOCAL_UTC_OFFSET_H = 7
DROP_VARS = {"Surface Albedo"}   # near-constant, no load or solar signal
PI_FLOOR = 0.05   # UE duals are 0 or 1 up to the tie-break term; anything below this is tie-break
LOAD_VARS = ("Temperature", "Relative Humidity", "GHI")   # what demand responds to; DNI/DHI/albedo are solar-plant inputs


def _system(system_config):
    import sys
    sys.path.insert(0, str(ROOT / "scripts-cvxpy"))
    from system import System
    return System(ROOT / "data", ROOT / "system-config", system_config, forced_outages=False)


class SFLData:
    """Per-bus net load targets (default) or, with agg=True, one shared load shape with renewables known."""

    def __init__(self, system_config="RTS-SFL", root=ROOT, agg=False, features="centers", lag=False,
                 load_vars=LOAD_VARS, heat=False, hist=False):
        d = root / "results" / "sfl" / system_config
        f, l = np.load(d / "features.npz"), np.load(d / "labels.npz")
        assert (f["dates"] == l["dates"]).all()
        self.dates = pd.to_datetime(l["dates"]) - pd.Timedelta(hours=LOCAL_UTC_OFFSET_H)
        self.years = self.dates.year.to_numpy()
        self.buses = l["buses"]
        self.net, self.ue, self.duals = l["net"], l["ue"], l["duals"]
        self.cost, self.gen_cost, self.ue_cost = l["cost"], l["gen_cost"], l["ue_cost"]
        n = len(self.dates)
        self.n_bus, self.T = self.net.shape[1:]
        self.system_config = system_config
        self.objective = str(l["objective"]) if "objective" in l.files else "cost"
        self.agg = agg
        doy = 2 * np.pi * f["doy"] / 365.25
        keep = [i for i, v in enumerate(f["nsrdb_vars"]) if v not in DROP_VARS]
        if agg:
            # Weather + calendar -> 24 h load shape. "centers": every hour of the load variables at each load
            # center; "buses": cross-bus mean and spread of all variables (the old control).
            names = list(f["nsrdb_vars"])
            if features == "centers":
                w = f["centers"][:, :, [names.index(v) for v in load_vars], :]
                blocks = [w.reshape(n, -1)]
                if lag:   # previous day's weather at the same points (same day where the record has a gap)
                    prev = np.r_[0, np.arange(n - 1)]
                    prev = np.where((self.dates[prev] + pd.Timedelta(days=1)) == self.dates, prev, np.arange(n))
                    blocks.append(w[prev].reshape(n, -1))
                temp = f["centers"][:, :, names.index("Temperature"), :]            # (n, centers, 24) deg C
                if heat:   # cooling degree-hours and humidex per center and hour: near-linear in the hot regime
                    rh = f["centers"][:, :, names.index("Relative Humidity"), :]
                    td = 243.04 * (np.log(np.clip(rh, 1, 100) / 100) + 17.625 * temp / (243.04 + temp)) / (
                        17.625 - np.log(np.clip(rh, 1, 100) / 100) - 17.625 * temp / (243.04 + temp))
                    e = 6.11 * np.exp(5417.753 * (1 / 273.16 - 1 / (273.15 + td)))
                    humidex = temp + 0.5555 * (e - 10.0)
                    blocks += [np.maximum(temp - 18.0, 0.0).reshape(n, -1), humidex.reshape(n, -1)]
                if hist:   # thermal history: daily max and min temperature per center over the previous 3 days
                    tmax, tmin = temp.max(axis=2), temp.min(axis=2)
                    for k in (1, 2, 3):
                        prev = np.clip(np.arange(n) - k, 0, n - 1)
                        prev = np.where((self.dates[prev] + pd.Timedelta(days=k)) == self.dates, prev, np.arange(n))
                        blocks += [tmax[prev], tmin[prev]]
            else:
                w = f["nsrdb"][:, :, keep, :]
                blocks = [w.mean(axis=1).reshape(n, -1), w.std(axis=1).reshape(n, -1)]
            dow = np.eye(7, dtype=np.float32)[self.dates.dayofweek]
            hol = self.dates.normalize().isin(USFederalHolidayCalendar().holidays(
                self.dates.min(), self.dates.max())).astype(np.float32)[:, None]
            self.X = np.concatenate(blocks + [np.stack([np.sin(doy), np.cos(doy)], 1), dow, hol], axis=1).astype(np.float32)
            self.ren = l["ren"]
            self.peak = self._peaks()
            # Shape = system load / total peak; its dual is the load-weighted sum of nodal prices.
            self.Y = ((self.net + self.ren).sum(axis=1) / self.peak.sum()).astype(np.float32)
            self.duals = np.einsum("b,nbt->nt", self.peak, l["duals"]).astype(np.float32)
            # Load-share-weighted dual per hour: under the "ue" OPF objective this is d(UE)/d(system load), in [0, 1].
            self.pi = np.einsum("b,nbt->nt", self.peak / self.peak.sum(), l["duals"]).astype(np.float32)
            self.pi[self.pi < PI_FLOOR] = 0.0   # drop the OPF tie-break contribution (<= 1e-4 x fuel cost)
            self.layout = None
        else:
            self.X = np.concatenate([f["nsrdb"][:, :, keep].reshape(n, -1), f["wtk"].reshape(n, -1),
                                     np.stack([np.sin(doy), np.cos(doy)], 1)], axis=1).astype(np.float32)
            self.Y = self.net.reshape(n, -1).astype(np.float32)
            # Column layout of X, so a per-bus model can unflatten it.
            self.layout = {"nsrdb": (self.n_bus, len(keep), self.T), "wtk": tuple(f["wtk"].shape[1:]), "doy": (2,)}
            self.wtk_pos = [list(self.buses).index(b) for b in f["wtk_buses"]]

    def _peaks(self):
        """(n_bus,) peak load in MW per bus, zero where there is no load."""
        s = _system(self.system_config)
        pos = {b: i for i, b in enumerate(self.buses)}
        p = np.zeros(self.n_bus, dtype=np.float32)
        for l in s.loads.values():
            p[pos[l.node_ID]] += l.peak_load
        return p

    def to_net(self, pred, idx):
        """(n, n_bus, T) net load from a flat prediction: per-bus net directly, or peak x shape - renewables."""
        if not self.agg:
            return pred.reshape(len(idx), self.n_bus, self.T)
        return self.peak[None, :, None] * pred[:, None, :] - self.ren[idx]

    def bus_constants(self):
        """(n_bus, 4) peak load, solar, wind, hydro capacity in MW, each column scaled to max 1."""
        s = _system(self.system_config)
        pos = {b: i for i, b in enumerate(self.buses)}
        c = np.zeros((self.n_bus, 4), dtype=np.float32)
        for l in s.loads.values():
            c[pos[l.node_ID], 0] += l.peak_load
        for r in s.variable_resources.values():
            c[pos[r.node_ID], 1 if r.resource_type == "solar" else 2] += r.nameplate_capacity
        for r in s.hydro_resources.values():
            c[pos[r.node_ID], 3] += r.nameplate_capacity
        return c / c.max(axis=0, keepdims=True)

    def split(self, train_years, val_years, test_years):
        """Index arrays for the three year sets."""
        return {k: np.where(np.isin(self.years, list(v)))[0]
                for k, v in (("train", train_years), ("val", val_years), ("test", test_years))}


class SharedScaler:
    """Standardize X with statistics pooled across buses, so one network sees absolute weather."""

    def __init__(self, arr, layout, min_std=1e-3):
        nb, nv, T = layout["nsrdb"]
        nw, nwv, _ = layout["wtk"]
        n0 = nb * nv * T
        n1 = n0 + nw * nwv * T
        a = arr[:, :n0].reshape(-1, nb, nv, T)
        m = np.tile(a.mean(axis=(0, 1)), (nb, 1, 1)).reshape(-1)
        s = np.tile(a.std(axis=(0, 1)), (nb, 1, 1)).reshape(-1)
        w = arr[:, n0:n1].reshape(-1, nw, nwv, T)
        mw = np.tile(w.mean(axis=(0, 1)), (nw, 1, 1)).reshape(-1)
        sw = np.tile(w.std(axis=(0, 1)), (nw, 1, 1)).reshape(-1)
        rest = arr[:, n1:]
        self.mean = np.concatenate([m, mw, rest.mean(axis=0)]).astype(np.float32)
        self.std = np.maximum(np.concatenate([s, sw, rest.std(axis=0)]), min_std).astype(np.float32)

    def fwd(self, a):
        return (a - self.mean) / self.std

    def inv(self, a):
        return a * self.std + self.mean


class Scaler:
    """Per-column standardization fit on the training rows."""

    def __init__(self, arr, min_std=1e-3):
        self.mean = arr.mean(axis=0)
        self.std = np.maximum(arr.std(axis=0), min_std)

    def fwd(self, a):
        return (a - self.mean) / self.std

    def inv(self, a):
        return a * self.std + self.mean
