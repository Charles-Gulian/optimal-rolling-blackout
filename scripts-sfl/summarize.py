"""Tabulate test metrics across runs: python scripts-sfl/summarize.py [RTS-SFL]"""

import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
COLS = ["run", "mode", "n_train", "dual_mix", "tau", "load_rmse_mw", "top20_peak_bias_mw", "peak_bias_mw",
        "ue_cost_true", "ue_cost_pred", "eue_true", "eue_pred", "shed_days_true", "shed_days_pred",
        "cost_bias", "cost_rmse", "best_val"]


def main(config="RTS-SFL"):
    rows = []
    for d in sorted((ROOT / "results" / "sfl" / config / "runs").glob("*/")):
        for f, tag in (("metrics_mse_init.json", "mse_init"), ("metrics_final.json", "final"), ("metrics_swa.json", "swa"), ("metrics.json", None)):
            p = d / f
            if not p.exists():
                continue
            m = json.load(open(p))
            m["run"] = d.name + ("" if tag is None else " (init)")
            m["n_train"] = len(m.get("train_years", []))
            rows.append({c: m.get(c) for c in COLS})
    if not rows:
        print("no finished runs yet"); return
    df = pd.DataFrame(rows)
    for c in ("ue_cost_true", "ue_cost_pred", "cost_bias", "cost_rmse"):
        df[c] = df[c] / 1e6
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))
    print("\nue_cost, cost_bias, cost_rmse in M$ (totals / per-day over 2016-2020); eue in MWh; biases are pred - true")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RTS-SFL")
