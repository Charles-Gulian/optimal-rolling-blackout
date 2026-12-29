# Speaker script, frames 5-7 (about 60 seconds each)

Every number below is from `results-summary.md`.

## Frame 5. Experiment: IEEE RTS-GMLC Test Power System

To test this I use the IEEE RTS-GMLC system: 73 buses sited over the U.S. Southwest, with its native generation fleet. The simulation is the optimal load shedding problem from earlier, with a B-theta DC power flow, minimizing unserved energy.

The data are seven years, 2019 to 2025, of EIA-930 Southwest demand, detrended, and NSRDB weather at five load centers. The plot shows the demand series: four training years in blue, three test years in orange. There are 35 load-shedding days in training and 55 in test.

I compare three models, all the same MLP. MSE and dual-weighted MSE each train for 60 epochs. UE-MSE is a cost fine-tune: it starts from the MSE weights and adds 10 epochs of unserved-energy MSE. The risk weight lambda is 50; it and the fine-tune budget were set by cross-validation on the training years. Three seeds each, and the test years were evaluated once.

## Frame 6. Results

These are test-block results, averaged over seeds. Load accuracy is essentially the same for all three models: 198, 202 and 199 megawatts of mean absolute error. The difference is in the tail. On the 100 highest-load hours the MSE model is 45 megawatts low, and it simulates 36.1 gigawatt-hours of unserved energy against a true 43.7. That is 17 percent too little: the Jensen gap from the challenge slide, in practice. Both risk-focused objectives remove the hot-hour bias and land at 44.4 and 46.1, plus 2 and plus 5 percent.

The figure on the right shows the mechanism on 8 August 2025, the test day where UE-MSE most outperforms MSE. The thermal fleet is fully committed through the evening, so unserved energy is simply load above the supply ceiling. Ground-truth load gives 2.4 gigawatt-hours unserved, the MSE forecast 1.6, UE-MSE 2.2. MSE under-predicts the evening peak; UE-MSE tracks it.

## Frame 7. Conclusions + Next Steps

Three conclusions. First, the under-estimation is real and has the predicted sign: least-squares training gives 17 percent too little unserved energy, and the risk-focused objectives correct it with load error within 4 megawatts.

Second, how: they correct the level of the forecast on hot days. They do not rank days any better. The price is false alarms, about two extra flagged days per year.

Third, the limits. 2025 is the hottest year of the record, and every model under-predicts its record days; the risk-focused objectives narrow that gap but do not close it. The aggregate also partly cancels across years: all models are high on 2023 and low on 2025. And the method needs a stationary weather-to-load relation.

Next: a larger data set in the Northeast, ten training years and eight test years, and a generative or probabilistic forecaster instead of point regression, aimed at that extrapolation limit.
