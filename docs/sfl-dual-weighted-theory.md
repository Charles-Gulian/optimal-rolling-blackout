# Population optimizers of the SFL losses, and what they say about EUE bias

Notes for the paper write-up (derived 2026-12-06). Notation as in the slides: weather $w$, demand $d \in \mathbb{R}^{T}$, forecast $\hat d = g(w)$, unserved energy $\mathrm{UE}(d)$ = optimal value of the OLS LP, convex in $d$, dual $\pi = \nabla \mathrm{UE}(d)$ (0/1 on this system, load-share weighted in the code). All optimizers are pointwise in $w$.

## 1. Direct load regression (MSE)

$\mathcal{L}_D = \mathbb{E}\|d - \hat d\|^2 \Rightarrow g^*(w) = \mathbb{E}[d \mid w]$.
By Jensen, $\mathrm{UE}(\mathbb{E}[d \mid w]) \le \mathbb{E}[\mathrm{UE}(d) \mid w]$: the MSE forecaster under-simulates expected unserved energy. Test result: $-17\%$ EUE.

## 2. Unserved-energy MSE (Approach 1)

$\mathcal{L}_U = \mathbb{E}[(\mathrm{UE}(d) - \mathrm{UE}(\hat d))^2] \Rightarrow \mathrm{UE}(g^*(w)) = \mathbb{E}[\mathrm{UE}(d) \mid w]$.
Calibrated on expected UE day by day. Optimizer is a set (UE is many-to-one; zero gradient on non-shedding days), so it is trained as $\mathcal{L}_D + \lambda \mathcal{L}_U$; as $\lambda \to \infty$ the optimizer is the projection of $\mathbb{E}[d \mid w]$ onto the UE-matching set. Here $\lambda$ trades load accuracy against enforcement of a target that does not change with $\lambda$. Non-shedding realizations stay in the loss (they contribute $(0 - \mathrm{UE}(\hat d))^2$), which is what keeps the $p$-weighting right.

## 3. Dual-weighted MSE (Approach 2)

$\mathcal{L}_R = \mathbb{E}[(d - \hat d)^\top W (d - \hat d)]$, $W = I + \lambda \pi \pi^\top$, $\pi$ evaluated at the realized $d$. First-order surrogate of $\mathcal{L}_U$ expanded at the truth: $\mathrm{UE}(\hat d) - \mathrm{UE}(d) \approx \pi^\top(\hat d - d)$.

**Optimizer (general).** $W$ depends on $d$ through $\pi$, so it does not cancel:
$$g^*_\lambda(w) = \mathbb{E}[W \mid w]^{-1}\, \mathbb{E}[W d \mid w] = (I + \lambda A)^{-1}(m + \lambda b),\quad A = \mathbb{E}[\pi\pi^\top \mid w],\ b = \mathbb{E}[\pi\pi^\top d \mid w],\ m = \mathbb{E}[d \mid w].$$
If $\pi$ were deterministic given $w$ the weight would cancel and $g^* = m$; the whole effect is the correlation between $\pi\pi^\top$ and $d$.

**One shedding pattern.** Day sheds with pattern $\pi_0$ w.p. $p = p(w)$, else $\pi = 0$. Then $A = p\pi_0\pi_0^\top$, $b = p\pi_0\, m_s$ with $m_s = \mathbb{E}[\pi_0^\top d \mid w, \text{shed}]$, and along $\pi_0$
$$\pi_0^\top g^*_\lambda = \frac{\pi_0^\top m + \lambda p \|\pi_0\|^2 m_s}{1 + \lambda p \|\pi_0\|^2},$$
a convex combination of the conditional mean and the shedding-conditional mean with weight $\lambda p\|\pi_0\|^2 / (1 + \lambda p \|\pi_0\|^2)$. Orthogonal to $\pi_0$ (hours that never shed) and on days with $p = 0$: $g^* = m$ exactly. Single-hour form: $g^*_\lambda = (m + \lambda p\, m_s)/(1 + \lambda p)$.

**Limit $\lambda \to \infty$ (equivalently $W = \pi\pi^\top$ with the MSE term as tie-break).** By eigen-decomposing $A$: $g^*_\infty = Qm + A^+ b$ ($Q$ = null-space projector, $A^+$ pseudoinverse) = Euclidean projection of $m$ onto $\{A \hat d = b\}$. One-pattern case: $\pi_0^\top g^*_\infty = m_s$, i.e. $g^*_\infty = \mathbb{E}[d \mid w, \text{shed}]$ in the single-hour picture. **$p$ cancels.** With $W = \pi\pi^\top$ alone, non-shedding realizations contribute $0$ to the loss whatever $\hat d$ is, so the loss only knows the shedding-conditional distribution.

## 4. Implication for EUE estimation (single hour, $\mathrm{UE}(d) = (d - c)^+$)

- Truth: $\mathbb{E}[\mathrm{UE} \mid w] = p\,(m_s - c)$.
- $\lambda \to \infty$: $\mathrm{UE}(g^*_\infty) = m_s - c = \mathbb{E}[\mathrm{UE} \mid w, \text{shed}] = \mathbb{E}[\mathrm{UE} \mid w]/p$. Over-prediction by $1/p$; exact only when $p = 1$. On days with tiny $p$ this is catastrophic.
- Bracket: $\mathrm{UE}(\mathbb{E}[d \mid w]) \le \mathbb{E}[\mathrm{UE} \mid w] \le \mathrm{UE}(\mathbb{E}[d \mid w, \text{shed}])$. MSE under, pure dual-weighted over, finite $\lambda$ interpolates.
- The $\lambda$ that hits the truth exists but depends on the day:
  $$\lambda^*(w) = \frac{p(m_s - c) - (m - c)}{p(1 - p)(m_s - c)}.$$
  A single global $\lambda$ cannot be right for every day; it can only make the *aggregate* EUE come out right.
- Finite $\lambda$ is self-limiting in $p$: for $\lambda p \ll 1$ the shift is $\approx \lambda p (m_s - m) \to 0$, so low-$p$ days keep the MSE forecast (UE $= 0$, slightly under). The forecaster acts like a threshold rule on $p$ at $p \sim 1/(\lambda\|\pi_0\|^2)$: below, MSE behaviour; above, pushed toward $m_s$ and over by up to $1/p$. Tuning $\lambda$ on aggregate EUE sets the threshold so the band of over-prediction balances the under-prediction below it.
- Predicted error structure: misses on the lowest-$p$ days that happened to shed, false alarms in the band just above threshold. Observed on test (2023-25, seed means): misses 11.0 to 9.3, false alarms 6.7 to 12.3; EUE $-17\%$ to $+2\%$; bias on hit days $-170$ to $-26$ MWh/day.

## 5. Claims for the paper

1. **$\lambda$ is part of the bias-correction theory, not just a regularization knob.** For the dual-weighted loss, $\lambda$ sets the limiting target: $\lambda = 0$ gives $\mathbb{E}[d \mid w]$ (under), $\lambda \to \infty$ gives $\mathbb{E}[d \mid w, \text{shed}]$ (over by $1/p$). There exists a $\lambda$ at which the aggregate EUE bias is removed (positive result, shown empirically at $\lambda = 50$: $+2\%$).
2. **Finding that $\lambda$ requires tuning on simulated EUE, and the right $\lambda$ is day-dependent,** so the correction is exact only in aggregate. This may be unrealistic operationally (needs a labelled validation set with enough shedding days; CV on 4 training years gave the knee at $\lambda \approx 50$).
3. **It is a level correction, not a skill improvement.** Ranking of days by predicted peak is unchanged (AUC 0.997 at every $\lambda$ on CV); per-event UE MAE is unchanged within seed noise (413 / 403 / 387 MWh/day); what moves is the bias on shedding days. The cost comes as roughly two extra flagged days per year.
4. **UE-MSE has the right target at every $\lambda$** (day-by-day calibration of expected UE), because non-shedding realizations stay in its loss; its $\lambda$ is a genuine accuracy-vs-enforcement trade-off. On this test block it lands within 5% with a 10-epoch fine-tune, at one LP solve per training day per epoch.

## 6. Caveats

- The code's $\pi$ carries load shares and `PI_FLOOR = 0.05`, so the effective scalar is $\lambda\|\pi_0\|^2$, not 50; thresholds must be read off the sweep, not the formula. With the floor applied before the outer product, the rank-1 term on a non-shedding day pins only the floor-weighted daily total of the error.
- Population argument assumes the model can see $p(w)$. With 4 training years, a day whose $p$ is below ~1/1461 never shows a shedding realization, its dual-term gradient is exactly zero, and it gets the MSE answer regardless of $\lambda$. The sample truncates the tail before the loss does.
- One-pattern case is a simplification; with several shedding patterns the constrained subspace has higher rank but the $p$-cancellation argument is unchanged pattern by pattern.
- Dual + cost fine-tune (dropped arm) reverted toward MSE: the fine-tune's MSE term re-anchors non-shedding days and undoes the dual tilt.
