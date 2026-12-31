# PROTOCOL_diag: equilibrium-confirmation diagnostics (lane DIAG, oxDNA-ENH programme)

Written 2026-12-28, committed BEFORE any diagnostic code, test or replay result exists. Branch `enh/diagnostics`
(from master f36f1f3a). Spec: `<WORK>/plan/PLAN.md` section 4 (gates E1-E9), LIT-B sections 4-5
(checklist T1-T17), RECON 5(e), R1 umbrella review sections 3, 4, 6.

Tags: HYPOTHESIS = threshold or rule chosen by us, no literature value (LIT-B states that no source gives numeric
cut-offs for R-hat, block plateau, round trips, detailed balance); REPORTED = from a source or the plan;
MEASURED = filled in later by tests (see "Amendments", dated).

Scope. Pure numpy/scipy diagnostics of sampling quality. No engine, no GPU, no production data. Every number below is
a default that a caller can override; a changed default after production data exist needs a new dated entry in
"Amendments" (the plan forbids tuning gates after seeing data). The thresholds of the plan gates E1-E9 are copied
literally; where the plan wording is ambiguous the chosen reading is stated in section 3 and flagged.

## 1. Conventions (all HYPOTHESIS unless marked)

C1. Integrated autocorrelation time `tau_int = 1 + 2 sum_{t=1}^{M} rho(t)` (FFT autocovariance, mean removed). Window M by
Sokal's automatic rule: the smallest M with `M >= c * tau(M)`, c = 5 (REPORTED rule, Sokal 1997; c = 5 is the common
choice, not a tested optimum). If no M below the series length satisfies the rule the estimate at the maximum lag is
returned with `window_found = False` and is a LOWER BOUND of tau (R1: "lower bounds in stuck windows"). `tau_int` is
floored at 1 (anti-correlated chains are not credited with ESS > N). Estimate flagged `reliable = False` when
`N < 50 tau` (HYPOTHESIS, emcee rule of thumb).
C2. Constant series (zero variance): `tau_int = N`, `ESS = 1`, flag `constant = True` (at most one independent sample).
C3. `ESS = N / tau_int`. Thinning stride for counting independent samples: `ceil(2 tau_int)` (plan E3).
C4. Burn-in by Chodera equilibration detection: candidate start `t0` on a grid of at most 100 points in `[0, N/2]`
(upper limit N/2 is a HYPOTHESIS that removes the known artefact of the estimator at the end of the series where
`g -> 1`), choose `t0` maximising `Neff(t0) = (N - t0) / tau_int(x[t0:])`, ties to the smaller `t0`. No fixed
fraction (plan E2, LIT-B T1). The caller may pass an explicit burn-in for comparison with R1's 10 %.
C5. Block averaging (Flyvbjerg-Petersen blocking by halving). Levels with at least 16 blocks are usable. Plateau
rule: relative spread `(max - min) / mean` of the SEM over the last three usable levels `<= 0.10 + 2 /
sqrt(2 (n_blocks_last - 1))` (10 % from LIT-B T2, plus two standard deviations of the sampling noise of an SEM from
n blocks); plateau SEM is the mean of those three levels; the plateau must not lie below the naive SEM. No plateau
(for example a drifting or stuck series) = flagged, the SEM is then reported as "not converged".
C6. Split R-hat: every chain is split in halves (burn-in removed first), classic Gelman-Rubin formula on the split
chains, plus the rank-normalised bulk and folded versions of Vehtari et al. 2021 (formula known; the paper's numeric
threshold is NOT verified per LIT-B T17, so this threshold is ours). Reported value = max(bulk, folded). Informational
threshold `R-hat <= 1.05` (HYPOTHESIS). Zero within-chain variance with different chain means gives `inf`.
C7. Two-sided agreement between a "folded-start" and an "unfolded-start" group of chains for one window or observable:
 z = |mean_A - mean_B| / sqrt(sem_A^2 + sem_B^2) with ESS-based SEM per group (sum over seeds of the per-chain
 variances of the means); KS distance D of the pooled ECDFs of the post-burn-in series (full series, not thinned;
 plan "blocked KS" is read as "ESS-aware KS": the series are not independent so D is reported together with its 95 %
 noise floor `1.358 sqrt((n1+n2)/(n1 n2))` with n = ESS); JSD (base 2, on 40 common bins) is reported, not gated.
C8. Per-window drift: split the post-burn-in series in halves; `drift_z = |mean_2 - mean_1| / sqrt(sem_1^2 + sem_2^2)`
with ESS-based SEM of each half.
C9. WHAM: own solver of the convex dual (L-BFGS followed by Newton polishing), no fixed iteration count; converged when
the max-norm of the gradient (per sample) `<= 1e-9`. Sample counts can be rescaled by ESS (`n_eff`) when the caller
wants honest weights. Free energies in kT, `F = -ln p`.
C10. MBAR: own implementation on the sample level (Newton with backtracking on the same dual, started from a
self-consistent iteration), independent of the histogram code; `pymbar` is used for a third cross-check only if
installable in a private venv. Overlap matrix `O_ij = sum_n N_j W_ni W_nj` (rows sum to 1).
C11. Delta-G for a threshold q_f: `-ln(P(q >= q_f) / P(q < q_f))`; undefined (None) if one side has zero mass and then
counts as NOT robust. Bayesian bootstrap (Rubin) over BLOCKS of every window series: block length `b = ceil(2 tau_int)`; if `N // b < 10` the
block length is reduced to `N // 10` and the window is flagged `ess_limited` (the interval is then an underestimate);
Dirichlet(1,..,1) weights over the blocks of each window, 400 draws, WHAM re-solved per draw (warm start), percentile interval 2.5 to 97.5.
C12. Round trips are counted on the REPLICA trajectory in COORDINATE space: a trip is a complete excursion
`x <= lo -> x >= hi -> x <= lo` (hysteresis, `lo` and `hi` are the structure-defined state boundaries). Burn-in aware:
only trips that START (the first `lo` visit) after the burn-in block count. Label-space trips (window index) are
computed too, for comparison with R1, never gated.
C13. Swap acceptance per neighbouring pair, from reconstructed swap trials, post burn-in.
C14. Swap-rule check: predicted acceptance `min(1, exp(lr))` recomputed from the logged pre-swap coordinates and the
window biases for every executed swap trial, compared with the executed outcome. Binomial-type z-score
`(obs - pred) / sqrt(sum p (1 - p))` pooled and per pair; wrong rule = `|z| > 4` (HYPOTHESIS) or relative mismatch
of the pooled acceptance above 0.05 with `|z| > 3`.
C15. Detailed-balance residual of a count matrix C: `chi2 = sum_{i<j} (C_ij - C_ji)^2 / (C_ij + C_ji)` with
dof = number of pairs with a visit, p-value from the chi-square law (a SCREENING statistic: transitions of one
chain are not independent, the type-I rate is measured in the tests and recorded below), relative residual
`sum |C_ij - C_ji| / sum (C_ij + C_ji)`. Flag at `p < 0.01` (HYPOTHESIS).
C16. Committor: `pB_hat = k / n` per configuration from n shots (`n >= 50`, plan E7). (a) transition-state-slice mode:
good coordinate = histogram peaked at 1/2: mean within 0.5 +- 0.1 and noise-corrected variance of the true committor
`var(pB_hat) - mean(pB_hat (1 - pB_hat) / (n - 1))` `<= 0.04` (sd 0.2). (b) transition-path / barrier-wide mode: flat =
chi-square test against the uniform law on 5 bins with p >= 0.01. (c) BIC screening: Peters-Trout form
`pB = (1 + tanh(a0 + sum a_i q_i)) / 2`, ML by L-BFGS, BIC = -2 lnL + m ln(total shots), all subsets up to size 3;
a coordinate set is "adequate" when it is in the best-BIC model and the best model beats the intercept-only model by
`Delta BIC >= 10` (HYPOTHESIS). Plan text says "committor histogram flat": that wording is ambiguous (for shooting
from one isosurface the good-coordinate signature is a peak at 1/2, for the transition-path ensemble it is flat);
both are implemented and the evaluator takes whichever the caller declares, default "ts_slice".
C17. Chapman-Kolmogorov (only to give DIAG a negative control for non-Markov chains; the MSM lane owns the MSM
estimator): `T(k tau)` from sliding-window counts against `T(tau)^k`, entrywise z with the binomial error of the row counts
(no correction for overlapping windows, so the test is anti-conservative in the other direction: type-I rate is measured
in the tests and recorded in Amendments), pass if the max over entries with expected count >= 20 of `|z| <= 4`
for k = 2..4 (HYPOTHESIS).

## 2. Gate thresholds E1-E9 (literal copy of the plan, HYPOTHESIS, fixed now)

| gate | check | threshold |
|---|---|---|
| E1 | at least 2 independent starts per side with seeds recorded | >= 2 per side; seeds recorded |
| E1 | per window: CV means of the two sides agree (z of C7) and KS (C7) | z <= 2 and D <= 0.2 in >= 90 % of windows |
| E2 | burn-in by Chodera (C4); drift between halves of the remainder (C8) | drift_z <= 1 in every window (fraction configurable, default 1.0) |
| E3 | ESS per window (C3) | >= 50 |
| E3 | run length per window | N >= 20 tau_int |
| E3 | per bin used for a free energy: counts on series thinned by stride ceil(2 tau); bins with unbiased probability >= 1e-3 | >= 50 |
| E4 | block-averaging plateau (C5) for every reported mean | plateau found |
| E4 | Bayesian-bootstrap 95 % interval width of each delta-G (C11) | <= 2 kT |
| E5 | pointwise profile difference between halves and between seeds, bins with bin-ESS >= 30, profiles renormalised on the common bins | <= 2 kT |
| E5 | WHAM vs MBAR delta-G | <= 0.5 kT |
| E5 | overlap matrix neighbouring windows O_k,k+1 and O_k+1,k | >= 0.03 |
| E6 | delta-G at q_fold -2, 0, +2 (units of the coordinate) | range <= 2 kT, all defined |
| E6 | q_fold defined from the structure, never from the native-start spread | attestation required (`q_fold_from_structure = True`) |
| E7 | committor test (C16) with >= 50 shots per configuration, or BIC screening (C16c) | pass; else "coordinate not sufficient" |
| E8 | exchange: median swap acceptance and minimum pair | median >= 0.2, no pair < 0.05, post burn-in |
| E8 | exchange: round trips in coordinate space (C12) | >= 2 per replica (every replica; R1's "median" rule is available as an option, not the default) |
| E8 | FFS: >= 2 independent flux estimates and block error on interface probabilities | flags supplied by the FFS lane |
| E8 | MSM: implied timescales flat in lag and Chapman-Kolmogorov passed | flags supplied by the MSM lane |
| E9 | known answer reproduced within the stated tolerance on T0/T1 and the deliberately wrong rule detected | both flags |

A gate with missing input is "not evaluated" and counts as NOT passed in the overall verdict.
A result that fails any gate is reported inconclusive with the numbers; no threshold is changed after seeing data
without a dated amendment below.

## 3. Reading decisions for ambiguous plan wording (flagged for the lead)

R1. E1 "within 2 SEM": z of C7 with the combined SEM of both sides (sqrt of the sum of squares).
R2. E2 "drift <= 1 SEM": z of C8 with the SEM of the difference of the halves. Expected false-reject rate on a
stationary chain at this threshold: about 0.32 per window (a z of 1 is one sigma). Calibration is measured in the tests
(`test_calibration.py`) and written in Amendments; a recommendation to move to 2 is a proposal, not applied.
R3. E3 "ESS >= 50 ... counted on series thinned by 2 tau_int": window ESS = N/tau >= 50 (R1 GA); per-bin counts on the
thinned series >= 50.
R4. E8 "round trips >= 2 per replica": every replica.
R5. E7 "committor histogram flat": see C16.

## 4. Replay target (regression, not tuning)

The R1 umbrella data (`<REVIEWS>/R1_umbrella/work/umb/`, 12 sets, and
`umbrella_folding_20261227.json`) run through the gate evaluator. Expected, written before running: all 12 sets fail;
the failure reasons are (i) coordinate-space round trips 0 and label-space round trips collapsing after burn-in
(burn-in artefact of the old G2), (ii) delta-G not robust against q_fold +-2 and q_fold not defined from the
structure, (iii) ESS of stuck windows of order 1 to tens. WHAM regression: the own solver reproduces the R1
`delta_g_fold_kT` of the 8 defined sets within 2e-3 kT with the same 10 % burn-in. These expectations are tests; a
mismatch is reported, not tuned away.

## 5. Toy system B8 (validation targets for UMBREX, FFS, MSM)

Double well `V(x) = V0 (x^2 - 1)^2` (kT = 1, default V0 = 6, overdamped diffusion constant D = 1), exact `p(x)` by
quadrature, exact mean first-passage time and exact FFS-type rate (last-visited-A definition) by quadrature, Kramers
rate `sqrt(V''(a)|V''(b)|)/(2 pi gamma) exp(-dV/kT)` as a sanity value (not an equality), samplers: per-move biased
Metropolis, block accept/reject filter on the UNBIASED kernel (the failed earlier design), window exchange sampler with
selectable swap rule (`correct`, `always`, `sign_flip`, `no_cross_terms`), FFS interface sampler, finite Markov chain
generator with known T (reversible birth-death, and a hidden-state lumped non-Markov chain for the CK negative control).
All generators take explicit seeds and are deterministic.

## 6. Tests with negative controls (written to fail on a wrong implementation)

AR(1) with known tau (ESS recovers N/tau); stuck chain flagged by R-hat and two-sided test; wrong swap rule detected by
C14; block-filter sampler does not cross the barrier the per-move sampler crosses; non-Markov chain fails CK; WHAM and
MBAR recover the analytic PMF of the toy; Chodera finds a planted burn-in; block averaging plateaus on AR(1) and does
not on a random walk; gate evaluator passes a synthetic ideal result and fails each gate when its input is broken.

## Amendments (dated 2026-12-28, all made BEFORE any production data; DIAG toy and R1-replay data only)

A1. Block-average noise allowance. C5 is implemented as written (`rel_tol = 0.10`, `noise_sigmas = 2.0`). A first draft
used 1 sigma; MEASURED on stationary AR(1) (N = 4000, phi = 0.9) it rejected 19 % of series, at 2 sigma 0 %. At 2 sigma
the false-plateau rate is 1 % on a random walk (N = 16384), 0 % on a linear drift, 3 % on a two-state switching series.
The second condition of C5 ("plateau SEM not below the naive SEM") was loosened from 0.9 to `(1 - tolerance)` because
the 0.9 factor alone rejected 12 % of white-noise series (N = 3000, 300 seeds); false-reject rate with the final
rule: 0.7 % there and 0.0 to 0.7 % for N = 3000 to 8000, phi = 0 to 0.9.
A2. Swap-rule check (C14), as implemented: wrong rule if `|z_pooled| > 4`, or (`|z_pair| > 4` for some pair and relative
gap of the pooled acceptance > 0.05), or `|z| > 8` in a reliability bin of the predicted probability (bins 0-0.1,
0.1-0.3, 0.3-0.6, 0.6-0.9, 0.9-1 with >= 100 trials). False alarms on 8 correct toy runs: 0; the three wrong rules
(`always`, `sign_flip`, `half`) give |z| of 37 to 156.
A3. Equilibration flag (C4). `detect_equilibration` reports `at_limit` (the maximising t0 is >= 95 % of the search limit
N/2: equilibration not detected inside the run) and E2 fails when any window has it. This was added after the first look
at the R1 replay, where the Chodera t0 of 11 of 12 sets sat at or within 7 % of the limit (with the flag: 10 of 12 sets have at
least one flagged window); the E2 verdict of all 12 R1 sets was already
FAIL from the half-drift criterion before the flag existed, so no replay verdict changed. Chodera cannot see a pure
linear drift (flat Neff curve; test_chodera_cannot_see_a_pure_drift_but_the_drift_test_does): E2's drift test and E4 do.
A4. Null calibration of the plan-literal thresholds (MEASURED on toy data; `python -m enh_diag.calibration`; 8 independent
ideal cells x 4 sets = 32 sets, 13 windows, 3000 blocks, double well v0 = 6, correct swap rule, per-move kernel,
`<WORK>/diag/calibration_toy.json`). Fraction of CORRECT, stationary sets that pass:
  plan-literal: E1 0.875, E2 0.031, E3 1.0, E4 0.94, E5-E9 1.0; all gates together 0.031.
Series-level measurements (tests/test_calibration.py): half-drift z <= 1 passes 65-70 % of stationary windows
(z <= 2: 94-95 %, z <= 3: 99-100 %); two-sided per-window z <= 2 and KS <= 0.2 passes 92-95 %, so "z <= 2 in >= 90 % of
windows" with 9 windows is equivalent to "all 9" and passes about half of the correct cells; KS <= 0.2 is resolvable
from an ESS of about 70 per chain (P(D <= 0.2) >= 0.98 for identical distributions at ESS 73).
FINDING FOR THE LEAD: the plan-literal E2 (drift z <= 1 in every window) rejects essentially every correct run; E1 rejects
about one in eight sets by multiplicity. This does not weaken the replay (R1 fails by orders of magnitude) but it
would make a good production run look inconclusive. Proposal (NOT applied by default; the plan values remain the
evaluator default): `gates.CALIBRATED_THRESHOLDS` = {e1_z_max 3.0, e2_drift_z_max 3.0, e3_bin_fraction 0.8,
e4_plateau_fraction 0.8}. Measured pass rate of correct sets with it: E1 1.0, E2 0.97, E3 1.0, E4 1.0, all gates 0.97
(31 of 32). The same calibrated thresholds on the R1 replay still fail all 12 sets (A9), and the
negative-control tests (block-filter kernel, wrong swap rule) also fail with them. The lead decides; a switch needs a new
dated decision before production data are looked at.
A5. Screens for detailed balance and Chapman-Kolmogorov (C15, C17): measured type-I rates: DB flag 0 of 100 (random
reversible 6-state chain, 30000 steps; the chi-square is conservative: median p = 0.83); CK pass 60 of 60 (max |z| 3.3).
Power: a driven 4-cycle gives relative residual 0.77 and p < 1e-6; the hidden-state lumped chain fails CK at 300000 steps
(max |z| 10). LIMITATION (test_detailed_balance_is_vacuous_for_a_one_dimensional_chain): on a line the count matrix is
symmetric for any rates, so the DB screen detects cycles only; for window exchange the DB check is the swap-rule check
(C14), because accepted swaps are symmetric in the label count matrix by construction.
A6. E3 quantity: with `ESS = N / tau` the criteria "ESS >= 50" and "N >= 20 tau" are nested (ESS >= 50 implies N/tau >= 50);
both are reported. Constant windows (zero variance) have ESS = 1 by C2.
A7. Round-trip counting convention: all-block label-space traversals reproduce the numbers of the R1 review exactly (506,
383, 1225, 58, 68). Post-burn counts differ by 1 to 2 from R1's (1, 2, 3, 1, 1 versus 2, 4, 5, 2, 3) because an
excursion that starts before the burn-in is not counted here (C12).
A8. pymbar 4.0.3 (private venv) agrees with the own MBAR: reduced free energies of 9 states within 1e-5
(test_pymbar_cross_check_if_installed); the own MBAR and the own WHAM agree to 1e-8 in p(x) on the toy and reproduce the R1
`delta_g_fold_kT` of the 8 defined sets within 2.9e-9 kT (the 4 undefined sets are undefined in both).
A9. Outcome of the section 4 expectations (MEASURED, `<WORK>/diag/replay_R1_plan_literal.json` and `_calibrated.json`,
200 bootstrap draws): all 12 R1 sets fail and no cell converges, as written in advance. Failing gates over the 12 sets
(plan-literal): E1 12, E2 12, E3 12, E4 11, E5 10, E6 12, E8 12 (E7, E9 not evaluated); calibrated thresholds: E1 12,
E2 11, E3 11, E4 11, E5 10, E6 12, E8 12 (only `1KIS_stock_native1` passes E2-E4 there). The three reasons named in
section 4 are present: coordinate-space round trips 0 in every replica of all 12 sets and label-space traversals collapsing
after the burn-in (506 to 1, 383 to 2, 1225 to 3, 58 to 1, 68 to 1); delta-G range over q_fold +-2 of 4.6 to 6.2 kT in the
6 native sets and undefined (P(Q >= q_fold) = 0) in the 1KIS unfolded sets, with q_fold not defined from the structure;
minimum window ESS 1.0 (1KIS v1.1 unfolded, windows pinned at one Q value) and below 20 in 10 of 12 sets.
A10. Committor flatness binning (C16b), found while porting to C++: the histogram of pB_hat used `np.histogram(range=(0, 1+1e-12))`, whose
edges (0.2, 0.4, 0.6000000000000001, ...) put values that sit exactly on an edge (k/n = 0.6) in the wrong bin. The bin is now
`floor(k n_bins / n)` from the integer counts (last bin closed) in Python and C++. No threshold changed; the chi-square of one
reference data set moved from 10.3 to 8.4. Python tests unchanged (5 committor tests pass).
A11. C++ port (`src/Diag/`, tool `oxDNA_diag`, tests `test/Diag/`, docs `docs/source/oxDNA_diag.md`). The Python code stays the reference oracle.
Every threshold, convention and gate rule above is implemented identically. Random streams differ (std::mt19937_64 versus numpy),
so toy generators and the bootstrap are compared statistically, all deterministic quantities to 1e-6 or better. The C++ unit
tests (242 checks) include every negative control of the Python suite; on the 12 R1 sets 264 of 264 comparisons agree
(`test/Diag/compare_python.py`). Compiled without -ffast-math. Measured speed-ups are in the docs page and the lane report.
