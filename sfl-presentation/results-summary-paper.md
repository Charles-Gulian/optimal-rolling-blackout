# Results summary for the paper (budget-matched arms)

Supersedes the model rows of `results-summary.md` for the write-up. Everything about the system, data, split and architecture there still holds. Slide files are unchanged; the paper files carry a `-paper` / `_paper` suffix.

## What changed

- Every arm now trains 60 + 10 epochs. MSE and DW-MSE continue from their 60-epoch weights for 10 epochs with their own loss (runs `wx_mse_ft10_s*`, `wx_dual_lam50_ft10_s*`); UE-MSE is the cost fine-tune as before (`wx_costmse_lam50_s*`). The second phase is identical across arms: lr 1e-4, cosine to zero, weight averaging from epoch 5, final weights. Only the loss differs.
- lambda = 50 kept. A lambda = 500 cost fine-tune (`wx_costmse_lam500_s*`) was run as a robustness check: EUE 45.5 GWh (seed range 43.5-47.0) vs 46.1 at lambda = 50, per-event UE MAE 389 vs 387, confusion counts within one day; bias on hit days -42 vs -24 MWh/day and top-100 bias -27 vs +16 MW. No improvement; state in one sentence.
- The 10 extra epochs change nothing for MSE and DW-MSE (every column within seed noise of the 60-epoch runs), so the earlier budget asymmetry did not drive the result.

## Results, test block 2023-2025, seed means (true EUE 43.7 GWh, 55 true shedding days)

| model | load MAE (MW) | bias top-100 hours (MW) | LOLE (days/yr) | EUE (GWh/yr) | EUE total (GWh) | daily UE MAE on shedding days (MWh/day) | bias on true shedding days (MWh/day) |
|---|---|---|---|---|---|---|---|
| Ground truth | - | - | 18.3 | 14.6 | 43.7 | - | - |
| MSE | 198 | -47 | 16.9 | 12.0 | 35.9 (34.4-36.8) | 413 | -183 |
| DW-MSE | 202 | +4 | 19.0 | 14.8 | 44.3 (44.2-44.6) | 401 | -48 |
| UE-MSE | 199 | +16 | 19.2 | 15.4 | 46.1 (43.7-48.2) | 387 | -24 |

EUE relative to ground truth: MSE -18%, DW-MSE +1%, UE-MSE +5%. Top-100-hour MAE: 227 / 241 / 212 MW. LaTeX: `results-table-paper.tex`.

Confusion matrix (1,095 test days, shed = simulated UE > 1 MWh), LaTeX in `confusion-table-paper.tex`:

| model | TP | FP | TN | FN | precision | recall |
|---|---|---|---|---|---|---|
| MSE | 44.0 | 6.7 | 1033.3 | 11.0 | 0.87 | 0.80 |
| DW-MSE | 44.7 | 12.3 | 1027.7 | 10.3 | 0.78 | 0.81 |
| UE-MSE | 45.7 | 12.0 | 1028.0 | 9.3 | 0.79 | 0.83 |

EUE by year (GWh), true / MSE / DW-MSE / UE-MSE: 2023: 18.2 / 22.1 / 27.9 / 26.9; 2024: 5.6 / 5.5 / 6.3 / 7.7; 2025: 20.0 / 8.3 / 10.1 / 11.4. Figure: `figures/sfl_test_eue_by_year_paper.pdf`.

Dispatch, 8 August 2025 (MSE seed 1 of the 60+10 run, UE-MSE seed 1): truth 2.4 GWh, MSE 1.6, UE-MSE 2.2. Figure: `figures/sfl_test_peak_dispatch_mse_vs_cost_2025-08-08_paper.pdf`. Peak-day (7 August 2025) three-panel figure: `figures/sfl_test_peak_dispatch_paper.pdf`.

## Point for the write-up

Both risk-focused arms are above the true EUE in aggregate yet still under-predict on the days that actually shed (-48 and -24 MWh/day). The excess comes from the false alarms, so the aggregate calibration is partly cancellation between misses and false alarms rather than pointwise correction. This matches the no-shed local minimum in `docs/sfl-dual-weighted-theory.md`: days whose conditional mean sits well below the supply ceiling stay misses at any finite lambda.
