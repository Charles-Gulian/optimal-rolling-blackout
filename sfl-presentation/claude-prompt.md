I am finishing a 6-minute Beamer talk (aspect ratio 16:9, Madrid theme) on "simulation-focused learning" for power-system reliability. The attached `presentation-orig.tex` has 8 frames. Frames 1-4 (title, Background, Challenge, Learning Approach) are final and must not be changed. Draft the LaTeX for the next three frames only, replacing the placeholder outlines that are there now, and keep everything else byte-for-byte:

- Frame 5 "Experiment: IEEE RTS-GMLC Test Power System"
- Frame 6 "Results"
- Frame 7 "Conclusions + Next Steps"

Hard constraints:
- The talk is 6 minutes, so each frame must be readable in about 60-75 seconds. No frame may overflow; keep bullets short (one line each), and no more than 5 bullets on any frame. Do not add frames.
- Use only the numbers and figures in the attached `results-summary.md`. Do not invent, round differently, or extrapolate. If something you want is not in the summary, leave it out.
- Figures live in `figures/` relative to the .tex file; reference them as `\includegraphics[...]{figures/<name>.pdf}` (the map is a PNG: `figures/rts_gmlc_map.png`). I am attaching PNG previews of every figure so you can judge layout and aspect ratios.
- Match the notation already used on frames 2-4: demand $\mathbf{d}$, forecast $\hat{\mathbf{d}} = \mathbf{g}_{\bm{\theta}}(\mathbf{w})$, $\text{UE}(\cdot)$, losses $\mathcal{L}_D$ and $\mathcal{L}_R$, "Approach #1: Unserved Energy MSE" and "Approach #2: Dual-Weighted MSE". Use the same `columns`, `block` and `itemize` style as the existing frames. The preamble already loads booktabs, graphicx, amsmath and bm; do not add packages.

Frame 5, Experiment (two figures side by side plus a short bullet list):
- Left: the RTS-GMLC geography map (`figures/rts_gmlc_map.png`). Right: the seven-year daily-peak load series colour-coded by the train/test split (`figures/sfl_load_timeseries_split.pdf`, wide aspect ratio, about 3:1).
- Bullets, drawn from the "Test system" and "Models and training" sections of the summary: the system (73 buses, native fleet, OLS with B-theta DC power flow, UE objective); the data (7 years EIA-930 Southwest demand, detrended; 7 years NSRDB weather at 5 load centers); the split (4 years train / 3 years test, with the shedding-day counts); the three models and their training budgets (MLP; MSE 60 epochs; dual-weighted MSE 60 epochs, lambda = 50; cost fine-tune = MSE weights + 10 epochs of unserved-energy MSE, lambda = 50; 3 seeds; settings chosen by cross-validation on the training years; test evaluated once).

Frame 6, Results (one table and one figure):
- A booktabs table with three model rows (MSE, Dual-weighted MSE, Cost fine-tune) and a "True" reference where it applies, with columns: load MAE (MW), bias in top-100 load hours (MW), predicted EUE on 2023-2025 (GWh) with the true value 43.7 shown. Use the exact numbers from the Results table in the summary. Bold the EUE column.
- Beside or below the table, the dispatch comparison `figures/sfl_test_peak_dispatch_mse_vs_cost_2025-08-08.pdf` (two panels stacked vertically, MSE above UE-MSE, on 8 August 2025, portrait, about 2:3, meant for the right column of a two-column layout with the table on the left). If space is tight, the dispatch figure takes priority over any extra bullets.
- At most two one-line takeaways under the table, for example: MSE under-estimates unserved energy by 17%; both risk-focused objectives recover it to within 5% with unchanged load MAE. The EUE-by-year bar chart (`figures/sfl_test_eue_by_year.pdf`) is available if you find a layout where it fits, but it is optional and the dispatch figure is not.

Frame 7, Conclusions + Next Steps:
- Three or four conclusion bullets from the "Interpretation" section: the bias exists with the predicted sign; the risk-focused objectives correct it (level correction on hot days, not better ranking); the price is roughly two extra flagged days per year; the limit is extrapolation to record years and the need for a stationary weather-to-load relation.
- Keep the two existing next-step bullets (larger data set in the Northeast; generative/probabilistic forecaster) and tie the second one to the extrapolation limit in a few words.

Output: the complete `.tex` file with only frames 5-7 changed, followed by a short list of the figure files the file references, so I can confirm they are all present. Then, separately, a 60-second speaker script for each of the three frames.
