"""
Train a weather -> net-load forecaster and score it through the OPF.

    python scripts-sfl/train.py --config RTS-SFL --mode sfl --train-years 2015 --val-years 2014 \
        --test-years 2016 2017 2018 2019 2020 --epochs 150 --sfl-start 100 --lam 1.0 --name sfl_1yr

Modes
    mse   plain MSE on standardized net load
    sfl   MSE + lam * squared cost error through the OPF layer (after --sfl-start); with --arch agg the
          error is in unserved energy, scaled to the dual-weighted term's units, duals at the prediction
    dual  with --sfl-start 0: the dual-weighted loss [pi^T (d - g(w))]^2 alone, trained from scratch;
          with --sfl-start > 0: MSE + lam * that term as a fine-tune from the best MSE checkpoint
    ue    e^T (I + lam * pi pi^T) e / T with pi = d(UE)/d(system load) per hour from the UE-objective OPF
          (0 to 1), trained from scratch (agg/linear only; e standardized, so lam = 0 is exactly the mse mode)
    cost  predict daily cost directly from weather (no net load, no OPF)
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import SFLData, Scaler, SharedScaler  # noqa: E402
from lp_layer import CostLayer, simulate  # noqa: E402
from models import mlp, PerBusNet  # noqa: E402
from netload_opf import build as build_opf  # noqa: E402

ROOT = HERE.parent


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="RTS-SFL")
    p.add_argument("--mode", choices=["mse", "sfl", "dual", "ue", "cost"], default="mse")
    p.add_argument("--train-years", type=int, nargs="+", required=True)
    p.add_argument("--val-years", type=int, nargs="*", default=[], help="empty = no per-epoch criterion (final-weights run)")
    p.add_argument("--test-years", type=int, nargs="*", default=[])
    p.add_argument("--eval-on", choices=["val", "test"], default="val",
                   help="which years the reported metrics use; test is for the one final pass only")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--sfl-start", type=int, default=100, help="epoch at which the cost term switches on")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sfl-lr", type=float, default=1e-4, help="learning rate once the cost term is on")
    p.add_argument("--cost-norm", choices=["mean", "std"], default="mean", help="daily-cost scale for the cost loss")
    p.add_argument("--dual-mix", type=float, default=0.0,
                   help="sfl gradient: weight on the true-net-load duals (0 local duals, 0.5 trapezoid, 1 true)")
    p.add_argument("--tau", type=float, default=0.5,
                   help="expectile level of the cost loss: under-prediction weighted tau, over-prediction 1-tau")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--hidden", type=int, default=None, help="default 512 for mlp, 256 for perbus")
    p.add_argument("--layers", type=int, default=2, help="hidden layers in the mlp/agg network")
    p.add_argument("--arch", choices=["mlp", "perbus", "agg", "linear"], default="mlp",
                   help="agg: system weather + calendar -> 24 h load shape, renewables known (needs labels with ren); "
                        "linear: the same with no hidden layer (ridge via weight decay)")
    p.add_argument("--features", choices=["centers", "buses"], default="centers",
                   help="agg/linear inputs: load-center weather or the cross-bus summary")
    p.add_argument("--lag", action="store_true", help="agg/linear: add the previous day's load-center weather")
    p.add_argument("--heat", action="store_true", help="agg/linear: add cooling degree-hours and humidex per center and hour")
    p.add_argument("--hist", action="store_true", help="agg/linear: add daily max/min temperature per center for the previous 3 days")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--eval-every", type=int, default=5, help="val cost evaluation cadence in the SFL phase")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping: end a phase after this many epochs without a val improvement (0 = off); "
                        "the fine-tune then starts right after the MSE phase stops")
    p.add_argument("--sfl-epochs", type=int, default=None, help="length of the fine-tune phase (default: epochs - sfl_start)")
    p.add_argument("--select", choices=["cost", "load", "loss"], default="cost",
                   help="fine-tune selection criterion on val: simulated-cost RMSE, load MSE, or the training loss itself")
    p.add_argument("--solver", choices=["CLARABEL", "GUROBI"], default="CLARABEL")
    p.add_argument("--no-sim", action="store_true", help="skip the OPF evaluations; write only the training log and val loss")
    p.add_argument("--mw", action="store_true", help="agg/linear: compute the loss on system load in MW instead of standardized shape")
    p.add_argument("--init", default=None, help="path to a model.pt to start from (fine-tuning)")
    p.add_argument("--cosine", action="store_true", help="cosine learning-rate decay to zero over --epochs")
    p.add_argument("--swa-start", type=int, default=None, help="epoch from which to average weights (default: --sfl-start)")
    return p.parse_args()


def predict(model, X, batch=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).numpy()


def val_cost_error(model, Xv, yscale, data, idx, opf):
    """RMSE of simulated daily cost on the validation days."""
    pred = data.to_net(yscale.inv(predict(model, Xv)), idx)
    sim = simulate(opf, pred)
    return float(np.sqrt(np.mean((sim[:, 0] - data.cost[idx]) ** 2)))


def evaluate(model, data, idx, xscale, yscale, opf, mode, cscale=None):
    """Simulation-based test metrics. Returns (metrics dict, per-day DataFrame)."""
    X = torch.tensor(xscale.fwd(data.X[idx]))
    true_cost, true_ue = data.cost[idx], data.ue[idx].sum(axis=(1, 2))
    years = data.years[idx]
    if mode == "cost":
        pred_cost = cscale.inv(predict(model, X)[:, 0])
        df = pd.DataFrame({"date": data.dates[idx], "year": years, "true_cost": true_cost, "pred_cost": pred_cost})
    else:
        pred = data.to_net(yscale.inv(predict(model, X)), idx)
        sim = simulate(opf, pred)
        true_peak, pred_peak = data.net[idx].sum(axis=1).max(axis=1), pred.sum(axis=1).max(axis=1)
        df = pd.DataFrame({"date": data.dates[idx], "year": years, "true_cost": true_cost, "pred_cost": sim[:, 0],
                           "true_ue_cost": data.ue_cost[idx], "pred_ue_cost": sim[:, 2],
                           "true_ue": true_ue, "pred_ue": sim[:, 3], "true_peak": true_peak, "pred_peak": pred_peak})
    err = df.pred_cost - df.true_cost
    m = {"cost_bias": float(err.mean()), "cost_rmse": float(np.sqrt((err ** 2).mean())),
         "total_cost_true": float(df.true_cost.sum()), "total_cost_pred": float(df.pred_cost.sum())}
    if mode != "cost":
        top = df.nlargest(20, "true_peak")
        m.update({
            "load_rmse_mw": float(np.sqrt(np.mean((pred - data.net[idx]) ** 2))),
            "sys_load_rmse_mw": float(np.sqrt(np.mean((pred.sum(axis=1) - data.net[idx].sum(axis=1)) ** 2))),
            "peak_bias_mw": float((df.pred_peak - df.true_peak).mean()),
            "top20_peak_bias_mw": float((top.pred_peak - top.true_peak).mean()),
            "top20_cost_bias": float((top.pred_cost - top.true_cost).mean()),
            "ue_cost_true": float(df.true_ue_cost.sum()), "ue_cost_pred": float(df.pred_ue_cost.sum()),
            "eue_true": float(df.true_ue.sum()), "eue_pred": float(df.pred_ue.sum()),
            "shed_days_true": int((df.true_ue > 1e-3).sum()), "shed_days_pred": int((df.pred_ue > 1e-3).sum()),
            "ue_cost_by_year_true": df.groupby("year").true_ue_cost.sum().to_dict(),
            "ue_cost_by_year_pred": df.groupby("year").pred_ue_cost.sum().to_dict(),
        })
    return m, df


def main():
    a = parse()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    agg = a.arch in ("agg", "linear")
    if agg and a.mode == "sfl" and a.sfl_start == 0 and not a.init:
        raise ValueError("--arch agg --mode sfl is a fine-tune: give --sfl-start > 0 or --init")
    if a.eval_on == "test" and not a.test_years:
        raise ValueError("--eval-on test needs --test-years")
    data = SFLData(a.config, agg=agg, features=a.features, lag=a.lag, heat=a.heat, hist=a.hist)
    idx = data.split(a.train_years, a.val_years, a.test_years)
    ev = idx[a.eval_on]   # the days every reported metric is computed on
    import cvxpy as cp
    opf = build_opf(a.config, solver=getattr(cp, a.solver))

    xscale = SharedScaler(data.X[idx["train"]], data.layout) if a.arch == "perbus" else Scaler(data.X[idx["train"]])
    yscale = Scaler(data.Y[idx["train"]])
    cscale = Scaler(data.cost[idx["train"]][:, None])
    cost_scale = float(cscale.std[0] if a.cost_norm == "std" else cscale.mean[0])
    Xtr = torch.tensor(xscale.fwd(data.X[idx["train"]])); Xv = torch.tensor(xscale.fwd(data.X[idx["val"]]))
    Ytr = torch.tensor(yscale.fwd(data.Y[idx["train"]])); Yv = torch.tensor(yscale.fwd(data.Y[idx["val"]]))
    Ctr = torch.tensor(data.cost[idx["train"]], dtype=torch.float32)
    Dtr = torch.tensor(data.duals[idx["train"]].reshape(len(idx["train"]), -1))
    Dv = torch.tensor(data.duals[idx["val"]].reshape(len(idx["val"]), -1 if len(idx["val"]) else 0))
    if agg and a.mode == "sfl":
        # UE through the LP: term = ((UE(net_hat) - UE(net)) / (P sigma_bar))^2 / T, the exact counterpart of the
        # dual-weighted term (same units, same gradient at the truth); duals at the prediction via CostLayer.
        if data.objective != "ue":
            raise ValueError("--arch agg --mode sfl needs labels from the UE-objective OPF")
        peak_t, Rtr = torch.tensor(data.peak), torch.tensor(data.ren[idx["train"]])
        UEtr = torch.tensor(data.ue[idx["train"]].sum(axis=(1, 2)), dtype=torch.float32)
        ue_unit = float(data.peak.sum() * yscale.std.mean())   # MWh per unit of standardized shape error per hour
    # Loss units: standardized shape (default) or MW of system load (--mw): e_mw = e * ystd * P.
    mw_scale = torch.tensor(yscale.std * data.peak.sum(), dtype=torch.float32) if (agg and a.mw) else None
    def shape_err(out, y):
        e = out - y
        return e * mw_scale if mw_scale is not None else e
    if a.mode == "ue":
        if not agg or data.objective != "ue":
            raise ValueError("--mode ue needs --arch agg or linear and labels from the UE-objective OPF")
        Ptr, Pv = torch.tensor(data.pi[idx["train"]]), torch.tensor(data.pi[idx["val"]])
        T = data.T
        def ue_loss(e, P):   # e already in the chosen units; (e*P).sum is the linearized UE error
            return ((e ** 2).sum(dim=1) + a.lam * (e * P).sum(dim=1) ** 2).mean() / T
    ystd, ymean = torch.tensor(yscale.std), torch.tensor(yscale.mean)

    n_out = 1 if a.mode == "cost" else data.Y.shape[1]
    if a.arch == "perbus":
        if a.mode == "cost":
            raise ValueError("--arch perbus predicts net load; use --arch mlp for --mode cost")
        model = PerBusNet(data.layout, data.wtk_pos, data.bus_constants(), a.hidden or 256)
    elif a.arch == "linear":
        model = nn.Linear(data.X.shape[1], n_out)
    else:
        model = mlp(data.X.shape[1], n_out, a.hidden or (256 if a.arch == "agg" else 512), a.layers)
    if a.init:
        model.load_state_dict(torch.load(a.init)); print(f"initialized from {a.init}", flush=True)
    print(f"{a.arch}: {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters, {data.X.shape[1]} inputs, "
          f"metrics on {a.eval_on} {sorted(set(data.years[ev]))}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs) if a.cosine else None
    swa_start = a.sfl_start if a.swa_start is None else a.swa_start
    mse = nn.MSELoss()
    n = len(Xtr)
    best, best_state, log = np.inf, None, []
    swa, n_swa = None, 0   # average of the weights over epochs >= sfl_start, a selection-free checkpoint
    t0 = time.perf_counter()
    name = a.name or f"{a.mode}_{len(a.train_years)}yr_s{a.seed}"
    out_dir = ROOT / "results" / "sfl" / a.config / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    sfl_epochs = a.sfl_epochs if a.sfl_epochs is not None else a.epochs - a.sfl_start
    if a.sfl_start == 0 and a.select == "cost":
        a.select = "loss"   # no MSE phase: select on the validation value of the loss being trained
    epoch, epoch_end, since_best, mse_epochs = 0, a.epochs, 0, None
    while epoch < epoch_end:
        sfl_on = a.mode in ("sfl", "dual") and epoch >= a.sfl_start
        if a.mode in ("sfl", "dual") and epoch == a.sfl_start and epoch > 0:   # sfl_start 0 = train the full loss from scratch
            mse_epochs, epoch_end, since_best = epoch, epoch + sfl_epochs, 0
            # Fine-tune from the best MSE model (or, with no early stopping, from the final MSE weights).
            if a.patience:
                model.load_state_dict(best_state)
            m0, df0 = evaluate(model, data, ev, xscale, yscale, opf, "mse", cscale)
            m0.update({"mode": "mse_init", "best_val_mse": float(best), "eval_on": a.eval_on})
            json.dump(m0, open(out_dir / "metrics_mse_init.json", "w"), indent=1, default=float)
            df0.to_csv(out_dir / "test_days_mse_init.csv", index=False)
            print(f"MSE-init test: cost bias {m0['cost_bias']/1e6:+.2f} M$/day, UE cost {m0['ue_cost_pred']/1e6:.0f} vs "
                  f"{m0['ue_cost_true']/1e6:.0f} M$, top-20 peak bias {m0['top20_peak_bias_mw']:+.0f} MW | {time.perf_counter()-t0:.0f}s", flush=True)
            opt = torch.optim.Adam(model.parameters(), lr=a.sfl_lr, weight_decay=a.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sfl_epochs) if a.cosine else None
            best = np.inf
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            opt.zero_grad()
            out = model(Xtr[b])
            if a.mode == "cost":
                loss = mse(out[:, 0], (Ctr[b] - cscale.mean[0]) / cost_scale)
            elif a.mode == "ue":
                loss = ue_loss(shape_err(out, Ytr[b]), Ptr[b])
            else:
                loss = mse(shape_err(out, Ytr[b]), torch.zeros_like(out))
                if sfl_on and a.mode == "sfl" and agg:
                    shape = out * ystd + ymean                                             # (B, T) fraction of peak
                    phys = peak_t[None, :, None] * shape[:, None, :] - Rtr[b]               # (B, n_bus, T) MW
                    ue_hat = CostLayer.apply(phys, opf, None, 0.0, "ue")
                    err = (ue_hat - UEtr[b]) / (1.0 if mw_scale is not None else ue_unit)
                    loss = loss + a.lam * (err ** 2).mean() / data.T
                elif sfl_on and a.mode == "sfl":
                    phys = (out * ystd + ymean).reshape(len(b), data.n_bus, data.T)
                    cost = CostLayer.apply(phys, opf, Dtr[b].reshape(len(b), data.n_bus, data.T), a.dual_mix)
                    err = (cost - Ctr[b]) / cost_scale
                    w = 2 * torch.where(err < 0, a.tau, 1 - a.tau)   # tau=0.5 -> plain squared error
                    loss = loss + a.lam * (w * err ** 2).mean()
                elif sfl_on:
                    lin = ((out - Ytr[b]) * ystd * Dtr[b]).sum(dim=1)   # pi^T (d - g(w)) in $/h
                    dual_loss = mse(lin / cost_scale, torch.zeros(len(b)))
                    loss = dual_loss if a.sfl_start == 0 else loss + a.lam * dual_loss
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        tot /= n

        # Model selection: val load MSE, or val simulated-cost RMSE once the cost term is on.
        if not len(idx["val"]):
            crit = None
        elif a.mode == "cost":
            crit = mse(torch.tensor(predict(model, Xv)[:, 0]), (torch.tensor(data.cost[idx["val"]], dtype=torch.float32) - cscale.mean[0]) / cost_scale).item()
        elif a.mode == "ue":
            with torch.no_grad():
                crit = ue_loss(shape_err(torch.tensor(predict(model, Xv)), Yv), Pv).item()
        elif sfl_on and a.select == "cost":
            if (epoch - a.sfl_start) % a.eval_every and epoch != epoch_end - 1:
                crit = None
            else:
                crit = val_cost_error(model, Xv, yscale, data, idx["val"], opf)
        elif sfl_on and a.select == "loss" and a.mode == "dual":
            with torch.no_grad():
                outv = torch.tensor(predict(model, Xv))
                linv = ((outv - Yv) * ystd * Dv).sum(dim=1) / cost_scale
                crit = ((linv ** 2).mean() if a.sfl_start == 0 else mse(outv, Yv) + a.lam * (linv ** 2).mean()).item()
        else:
            crit = mse(shape_err(torch.tensor(predict(model, Xv)), Yv), torch.zeros_like(Yv)).item()
        if crit is not None and crit < best:
            best, best_state, since_best = crit, {k: v.clone() for k, v in model.state_dict().items()}, 0
        elif crit is not None:
            since_best += 1
        log.append({"epoch": epoch, "train_loss": tot, "val_crit": crit, "sfl_on": sfl_on})
        if sched is not None:
            sched.step()
        if epoch >= swa_start:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            swa = sd if swa is None else {k: (swa[k] + v if v.is_floating_point() else v) for k, v in sd.items()}
            n_swa += 1
        if epoch % 10 == 0 or sfl_on or epoch == epoch_end - 1:
            print(f"epoch {epoch:4d} | train {tot:.4f} | val {crit if crit is None else round(crit, 4)} | "
                  f"{'SFL' if sfl_on else a.mode} | {time.perf_counter() - t0:.0f}s", flush=True)
        epoch += 1
        if a.patience and since_best >= a.patience:
            if sfl_on or a.mode not in ("sfl", "dual"):
                print(f"early stop at epoch {epoch - 1} (no val improvement for {a.patience} epochs)", flush=True)
                break
            a.sfl_start = epoch   # MSE phase converged: start the fine-tune now
            print(f"MSE phase stopped at epoch {epoch - 1}; fine-tune starts", flush=True)

    final_state = {k: v.clone() for k, v in model.state_dict().items()}
    swa = final_state if swa is None else {k: (v / n_swa if v.is_floating_point() else v) for k, v in swa.items()}
    if a.no_sim:
        pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
        json.dump({"best_val": float(best), "epochs_run": epoch, "final_val": log[-1]["val_crit"], "mode": a.mode, "arch": a.arch,
                   "train_years": a.train_years, "val_years": a.val_years, "seed": a.seed, "lr": a.lr, "wd": a.wd, "batch": a.batch,
                   "hidden": a.hidden, "layers": a.layers, "patience": a.patience, "cosine": a.cosine, "lam": a.lam}, open(out_dir / "trainlog.json", "w"), indent=1)
        print(f"no-sim: best val {best:.4f}, final val {log[-1]['val_crit']}, {epoch} epochs; wrote {out_dir}"); return
    for tag, state in (("final", final_state), ("swa", swa)):
        model.load_state_dict(state)
        m1, df1 = evaluate(model, data, ev, xscale, yscale, opf, a.mode, cscale)
        m1.update({"mode": a.mode, "checkpoint": tag, "train_years": a.train_years, "val_years": a.val_years,
                   "seed": a.seed, "eval_on": a.eval_on, "arch": a.arch, "features": a.features, "lag": a.lag, "lam": a.lam,
                   "heat": a.heat, "hist": a.hist,
                   "epochs_run": epoch, "mse_epochs": mse_epochs, "patience": a.patience, "select": a.select, "wd": a.wd,
                   "hidden": a.hidden, "layers": a.layers})
        json.dump(m1, open(out_dir / f"metrics_{tag}.json", "w"), indent=1, default=float)
        df1.to_csv(out_dir / f"test_days_{tag}.csv", index=False)
        print(f"{tag} checkpoint ({a.eval_on}): UE cost {m1.get('ue_cost_pred', 0)/1e6:.0f} vs {m1.get('ue_cost_true', 0)/1e6:.0f} M$, "
              f"cost RMSE {m1['cost_rmse']/1e6:.2f} M$, shed days {m1.get('shed_days_pred')} vs {m1.get('shed_days_true')}", flush=True)
    torch.save(final_state, out_dir / "model.pt")   # final weights: the reported checkpoint and the fine-tune init
    if best_state is None:
        best_state = final_state
    model.load_state_dict(best_state)
    metrics, df = evaluate(model, data, ev, xscale, yscale, opf, a.mode, cscale)
    metrics.update({"mode": a.mode, "train_years": a.train_years, "val_years": a.val_years,
                    "test_years": a.test_years, "eval_on": a.eval_on, "arch": a.arch, "features": a.features, "lag": a.lag,
                    "lam": a.lam, "dual_mix": a.dual_mix, "tau": a.tau, "seed": a.seed, "best_val": float(best),
                    "epochs_run": epoch, "mse_epochs": mse_epochs, "patience": a.patience, "select": a.select, "wd": a.wd,
                    "hidden": a.hidden, "layers": a.layers})

    json.dump(metrics, open(out_dir / "metrics.json", "w"), indent=1, default=float)
    df.to_csv(out_dir / "test_days.csv", index=False)
    pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
    torch.save(best_state, out_dir / "model_best.pt")
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=1, default=float))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
