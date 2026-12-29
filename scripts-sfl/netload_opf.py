"""
Day-ahead DC-OPF in nodal net demand: thermal, storage, flows, unserved energy.

    objective "cost":  min  sum_t c' p_t + voll * 1' u_t
    objective "ue":    min  sum_t 1' u_t + eps * sum_t c' p_t      (eps = 1e-4, a tie-breaker)
    s.t. G p_t + S (dis_t - ch_t) - K f_t + (dneg_t - curt_t) = dpos_t - u_t
         0 <= u_t <= dpos_t,  0 <= curt_t <= dneg_t
         thermal, storage (cyclic SOC), DC line limits

Net demand d = dpos - dneg is the only time-varying input; its positive part is
sheddable at VoLL, its negative part (local renewable surplus) is a free
curtailable injection. The nodal balance dual is d(objective)/d(d): $/MWh under
"cost", MWh/MWh (0 to 1, the share of an extra MW that goes unserved) under "ue".
Reported cost, gen_cost and ue_cost are always the economic values of the dispatch.
"""

import pathlib
import sys
import time

import cvxpy as cp
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts-cvxpy"))
from system import System  # noqa: E402

T = 24
VOLL = 2.2e4   # $/MWh
BASE_MVA = 100.0
UE_TIEBREAK = 1e-4   # weight on generation cost under the "ue" objective: unique dispatch, well-conditioned LP
FALLBACK_SOLVERS = ("GUROBI", "SCS")   # tried in order if the primary solver fails on a day
OBJECTIVE = {"RTS-SFL": "ue", "RTS-SFL-LIN": "ue", "RTS-SFL-LIN-118": "ue", "RTS-SFL-WX": "ue"}   # per-config default; everything else minimizes cost


class NetLoadOPF:
    def __init__(self, system: System, voll=VOLL, solver=cp.CLARABEL, solver_options=None, objective="cost"):
        # CLARABEL by default: matches Gurobi to 1e-7 on this LP, same speed, and no WLS
        # token round-trip to fail or session cap to hit, so runs can go in parallel.
        self.system = system
        self.voll = voll
        self.objective = objective
        self.solver = solver
        self.solver_options = solver_options or {}

        self.buses = list(system.nodes.keys())
        bus_pos = {b: i for i, b in enumerate(self.buses)}
        nb = len(self.buses)

        # Thermal units: incidence, capacity, marginal cost.
        th = list(system.thermal_resources.values())
        self.thermal = [r.name for r in th]
        self.G = np.zeros((nb, len(th)))
        for j, r in enumerate(th):
            self.G[bus_pos[r.node_ID], j] = 1.0
        self.pmax = np.array([r.nameplate_capacity for r in th])
        self.cost = np.array([r.variable_costs for r in th])

        # Storage units.
        st = list(system.storage_resources.values())
        self.storage = [r.name for r in st]
        self.S = np.zeros((nb, len(st)))
        for j, r in enumerate(st):
            self.S[bus_pos[r.node_ID], j] = 1.0
        self.smax = np.array([r.pmax for r in st])
        self.emax = np.array([r.max_SOC for r in st])
        self.eff = np.array([r.efficiency for r in st])

        # Lines: K is (lines x buses) oriented incidence, b the susceptance.
        ln = list(system.lines.values())
        self.lines = [l.name for l in ln]
        self.K = np.zeros((len(ln), nb))
        for i, l in enumerate(ln):
            self.K[i, bus_pos[l.from_node_ID]] = 1.0
            self.K[i, bus_pos[l.to_node_ID]] = -1.0
        self.fmax = np.array([l.max_flow for l in ln])
        self.b = np.array([BASE_MVA / l.X for l in ln])
        self.ref = [bus_pos[n.name] for n in system.nodes.values() if n.node_type == "Ref"]

        self._build()

    def _build(self):
        nb, ng, ns, nl = len(self.buses), len(self.thermal), len(self.storage), len(self.lines)
        self.dpos = cp.Parameter((nb, T), nonneg=True)
        self.dneg = cp.Parameter((nb, T), nonneg=True)

        self.p = cp.Variable((ng, T), nonneg=True)
        self.u = cp.Variable((nb, T), nonneg=True)
        self.curt = cp.Variable((nb, T), nonneg=True)
        self.f = cp.Variable((nl, T))
        self.theta = cp.Variable((nb, T))
        self.ch = cp.Variable((ns, T), nonneg=True)
        self.dis = cp.Variable((ns, T), nonneg=True)
        self.soc = cp.Variable((ns, T), nonneg=True)

        injection = self.G @ self.p + self.S @ (self.dis - self.ch) - self.K.T @ self.f
        self.balance = injection + (self.dneg - self.curt) == self.dpos - self.u

        self.ue_cap = self.u <= self.dpos
        cons = [
            self.balance,
            self.ue_cap,
            self.curt <= self.dneg,
            self.p <= self.pmax[:, None],
            self.f == cp.multiply(self.b[:, None], self.K @ self.theta),
            self.f <= self.fmax[:, None],
            self.f >= -self.fmax[:, None],
            self.theta[self.ref, :] == 0,
            self.ch <= self.smax[:, None],
            self.dis <= self.smax[:, None],
            self.soc <= self.emax[:, None],
        ]
        # Cyclic SOC: soc[t] = soc[t-1] + eff * ch[t-1] - dis[t-1], index mod T.
        prev = np.roll(np.arange(T), 1)
        cons.append(self.soc == self.soc[:, prev]
                    + cp.multiply(self.eff[:, None], self.ch[:, prev]) - self.dis[:, prev])

        self.gen_cost = cp.sum(self.cost @ self.p)
        self.ue_cost = self.voll * cp.sum(self.u)
        if self.objective == "ue":
            obj = cp.sum(self.u) + UE_TIEBREAK * self.gen_cost
        else:
            obj = self.gen_cost + self.ue_cost
        self.prob = cp.Problem(cp.Minimize(obj), cons)
        assert self.prob.is_dcp(dpp=True)

    def solve(self, d_net):
        """d_net: (buses, T) MW. Returns a dict with cost pieces, UE, and duals."""
        d_net = np.asarray(d_net, dtype=float)
        self.dpos.value = np.maximum(d_net, 0.0)
        self.dneg.value = np.maximum(-d_net, 0.0)
        t0 = time.perf_counter()
        try:
            self.prob.solve(solver=self.solver, warm_start=True, **self.solver_options)
            ok = self.prob.status in ("optimal", "optimal_inaccurate")
        except cp.error.SolverError:
            ok = False
        for name in FALLBACK_SOLVERS if not ok else ():
            if name not in cp.installed_solvers():
                continue
            try:
                self.prob.solve(solver=getattr(cp, name), warm_start=False)
                ok = self.prob.status in ("optimal", "optimal_inaccurate")
            except cp.error.SolverError:
                ok = False
            if ok:
                break
        if not ok:
            raise RuntimeError(f"all solvers failed (last status {self.prob.status})")
        lam = np.asarray(self.balance.dual_value)
        # cvxpy's dual sign on `lhs == rhs` makes -lam = d(cost)/d(rhs); rhs holds +dpos. d also bounds u <= dpos,
        # whose multiplier mu is nonzero only where a bus's whole load is shed (u = dpos); add it there. Where dpos = 0
        # the bound is degenerate (u = 0 = dpos) and its multiplier is arbitrary, so it is masked out.
        mu = np.asarray(self.ue_cap.dual_value)
        duals = -lam - np.where(self.dpos.value > 0, mu, 0.0)
        return {
            "obj": float(self.prob.value),
            "cost": float(self.gen_cost.value + self.ue_cost.value),
            "gen_cost": float(self.gen_cost.value),
            "ue_cost": float(self.ue_cost.value),
            "ue": np.asarray(self.u.value),
            "curtail": np.asarray(self.curt.value),
            "duals": duals,
            "solve_time": time.perf_counter() - t0,
        }

    def dispatch(self, d_net=None):
        """System-level hourly dispatch of the last solve as a DataFrame."""
        return pd.DataFrame({
            "net demand": (self.dpos.value - self.dneg.value).sum(axis=0),
            "thermal": self.p.value.sum(axis=0),
            "storage charge": self.ch.value.sum(axis=0),
            "storage discharge": self.dis.value.sum(axis=0),
            "curtailment": self.curt.value.sum(axis=0),
            "unserved energy": self.u.value.sum(axis=0),
        })


def build(system_config="RTS-ORB-HR", **kw):
    system = System(ROOT / "data", ROOT / "system-config", system_config, forced_outages=False)
    kw.setdefault("objective", OBJECTIVE.get(system_config, "cost"))
    return NetLoadOPF(system, **kw)
