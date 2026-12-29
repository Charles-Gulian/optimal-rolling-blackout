# Results summary for the SFL slides (experiment, results, conclusions)

All numbers below are final. Figures referenced are in `sfl-presentation/figures/` (PDF for LaTeX, PNG preview).

## Test system (Experiment slide)

- IEEE RTS-GMLC: 73 buses, 120 branches, 51 load buses, three regions sited over the US Southwest (Arizona / southern Nevada / southern California). Figure: `figures/rts_gmlc_map.png` (from the NREL RTS-GMLC repository docs; red = generation capacity, green = peak load).
- Native RTS-GMLC fleet, 14.5 GW nameplate: gas CC 3,550 MW, wind 2,508, coal/oil steam 2,401, gas/oil CT 1,725, utility PV 1,554, rooftop PV 1,161, hydro 1,000, nuclear 400, CSP 200, storage 50. Effective firm supply at the evening peak is about 8.6 GW (thermal 8.1 GW plus hydro and residual wind), which is what produces load shedding on hot evenings.
- Network model: B-theta DC power flow with line limits; unserved energy and curtailment as nodal slacks; day-ahead LP over 24 h with storage. OPF objective = minimize total unserved energy (the OLS problem on slide 2). Nodal duals of the balance constraint give dUE/dd exactly (they are 0 or 1 on this system).
- Load: 7 years (2019-2025) of hourly EIA-930 demand for the "Southwest" region (APS, SRP, TEP, EPE, PNM, WALC), 61,368 hours. Detrended by regressing annual mean demand on year and annual cooling degree-hours and subtracting the year term (295 MW/yr of flat base-load growth, mostly data centers). Normalized so the median annual peak = 1, scaled to 1.20 x the RTS-GMLC coincident peak (system peak 9,830 MW), allocated to buses by the fixed RTS-GMLC bus shares.
- Weather: 7 years of hourly NSRDB (NREL) data at five load centers (Phoenix, Tucson, Albuquerque, El Paso, Yuma): temperature, relative humidity, GHI. Inputs per day = 24 h x 3 variables x 5 centers + day-of-year (sin/cos) + day-of-week + holiday flag = 370 features.
- Renewables and hydro: RTS-GMLC native 2020 unit profiles reused as a fixed annual climatology, treated as known.
- Split: train 2019-2022 (1,461 days, 35 load-shedding days, 25 GWh unserved), test 2023-2025 (1,096 days, 55 load-shedding days, 43.7 GWh). Shedding is 1-6 hours per event, 16:00-21:00 local, in June-September. Figure: `figures/sfl_load_timeseries_split.pdf` (daily peak load, blue = train, orange = test, black dots = shedding days).

## Models and training (Experiment slide)

- Forecaster g_theta: MLP 370 -> 256 -> 256 -> 24 (ReLU, 0.17 M parameters), predicts the 24-h system load shape; nodal load = bus share x shape; net load = load - known renewables. Same architecture for every model.
- Three models, three random seeds each (results are seed means; seed spread is < 1 GWh for MSE and dual, ~4 GWh for the fine-tune):
  1. **MSE** (direct load regression, L_D): 60 epochs, Adam, lr 3e-4, batch 32, weight decay 1e-4, cosine schedule to zero, no early stopping, final weights.
  2. **Dual-weighted MSE** (Approach 2, L_D + lambda * dual-weighted term, lambda = 50): same recipe, 60 epochs from scratch. No solver in the loop.
  3. **UE-MSE (cost fine-tune)** (Approach 1, L_D + lambda * (UE(d) - UE(d_hat))^2, lambda = 50, exact gradient through the LP with duals at the prediction): the MSE model's final weights fine-tuned for 10 epochs at lr 1e-4 (cosine). One LP solve per training day per epoch (~1,460 solves/epoch, ~2.7 min/epoch).
- lambda = 50 and the fine-tune budget were chosen by 4-fold cross-validation on 2019-2022 (hold out one year at a time). The test block was evaluated exactly once with the frozen settings.
- Losses are in MW. Budget asymmetry to state honestly: 60 / 60 / 60+10 epochs.

## Results (Results slide): test block 2023-2025, seed means

| model | load MAE (MW) | bias in top-100 load hours (MW) | LOLE (days/yr) | EUE (GWh/yr) | daily UE MAE on shedding days (MWh/day) |
|---|---|---|---|---|---|
| Ground truth | - | - | 18.3 | 14.6 | - |
| MSE | 198 | **-45** | 16.9 | 12.0 | 413 |
| DW-MSE (dual-weighted) | 202 | +4 | 19.3 | 14.8 | 403 |
| UE-MSE (cost fine-tune) | 199 | +16 | 19.2 | 15.4 | 387 |

Per-year values = test-block totals / 3 (totals: EUE 43.7 / 36.1 / 44.4 / 46.1 GWh; shedding days 55 / 50.7 / 58.0 / 57.7). EUE relative to ground truth: MSE -17%, DW-MSE +2%, UE-MSE +5% (state these in the bullets, not the table). LOLE = days per year with simulated unserved energy > 1 MWh. Daily UE MAE is over the days on which the ground truth or the forecast sheds load (about 60 days); the mean true event is 790 MWh, and the three models differ within seed noise on this metric. Their bias on the 55 true shedding days is -180 / -49 / -24 MWh/day: the risk-focused objectives centre the per-event error rather than shrink it. LaTeX in `results-table.tex`. Precision / recall of shedding days: 0.87 / 0.80, 0.79 / 0.83, 0.79 / 0.83.

Top-100 hours = the 100 highest true-load hours of the test block (mean 9,509 MW, max 10,021 MW).

Confusion matrix of load-shedding days (a day sheds if its simulated unserved energy exceeds 1 MWh; 1,095 test days, 55 true shedding days; seed means). LaTeX version in `confusion-table.tex`.

| model | TP | FP | TN | FN | precision | recall |
|---|---|---|---|---|---|---|
| MSE | 44.0 | 6.7 | 1033.3 | 11.0 | 0.87 | 0.80 |
| Dual-weighted MSE | 45.7 | 12.3 | 1027.7 | 9.3 | 0.79 | 0.83 |
| UE-MSE | 45.7 | 12.0 | 1028.0 | 9.3 | 0.79 | 0.83 |

EUE by year (GWh), true / MSE / dual / cost fine-tune: 2023: 18.2 / 22.3 / 28.0 / 26.9; 2024: 5.6 / 5.5 / 6.4 / 7.7; 2025: 20.0 / 8.3 / 10.0 / 11.4. Figure: `figures/sfl_test_eue_by_year.pdf` (grey = true, whiskers = seed range).

Dispatch comparison, 8 August 2025 (the test day where UE-MSE most outperforms MSE, consistent across seeds): ground-truth load gives 2.4 GWh unserved; the MSE forecast gives 1.6 GWh (1.55); the UE-MSE forecast gives 2.2 GWh. Figure: `figures/sfl_test_peak_dispatch_mse_vs_cost_2025-08-08.pdf` (two panels stacked vertically, MSE above UE-MSE; stack = solar, wind, hydro, thermal, storage, unserved; solid = dispatched load from the forecast, dotted = ground-truth load, whose UE is in the legend). The thermal fleet is fully committed through the evening, so unserved energy is simply the load above the supply ceiling; MSE under-predicts the evening peak, UE-MSE tracks it.

For reference only (not for the slides): on the test-block peak day, 7 August 2025 (10,021 MW), the numbers are ground truth 3.8 GWh, MSE 2.3, UE-MSE 2.7; figure `figures/sfl_test_peak_dispatch_mse_vs_cost.pdf`.

## Interpretation (for the Results / Conclusions slides)

1. The under-estimation is real and has the predicted sign: the MSE forecaster is unbiased in load (198 MW MAE) but 45 MW low on the hottest hours, and simulates 17% too little unserved energy. This is the Jensen gap of slide 3 in practice.
2. Both risk-focused objectives remove it (within 2% and 5% of the true EUE) at no cost in load MAE. They do so by removing the hot-hour bias, not by forecasting better: on cross-validation the ranking of days by predicted peak was identical for all objectives (AUC 0.997 for every lambda). The cost fine-tune is also the most accurate model on the top-100 hours (212 MW MAE).
3. Price: false alarms roughly double (6.7 -> 12 over three years, i.e. about two extra flagged days per year). The dual-weighted loss costs 4 MW of load MAE; the exact cost fine-tune costs nothing in accuracy but needs an LP solve per training example.
4. Limits: (a) the aggregate calibration partly cancels across years: all models are high on 2023 and low on 2025, right on 2024; (b) extrapolation: 2025 is the hottest year of the record after detrending and all models under-predict its record days by 300-500 MW; the risk-focused objectives narrow but do not close that gap; (c) the correction amplifies whatever bias the data pipeline leaves in the tail, so a stationary weather-to-load relation (checked by load-at-given-temperature across years) is a precondition.

One-sentence version: training the load forecaster to match simulated unserved energy removes the 17% under-estimation of reliability risk that least-squares regression produces, at no cost in load accuracy and at the price of about two extra flagged days a year; it corrects the level of the forecast on hot days rather than its ability to extrapolate to unprecedented ones.

## Next steps already on the Conclusions slide (keep)

- Larger data set (10 years train / 8 years test) in a different region (Northeast US).
- Generative / probabilistic forecaster instead of point regression (would address the extrapolation and the by-year cancellation: the risk-focused point forecast matches E[UE | w] by design, but cannot represent the spread).
