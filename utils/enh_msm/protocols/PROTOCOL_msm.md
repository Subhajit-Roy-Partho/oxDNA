# PROTOCOL_msm.md: many short runs + MSM + adaptive sampling, DNA 18-nt hairpin (stage 1)

Written 2026-12-28 (lane MSM, branch enh/msm-adaptive), committed BEFORE any production data.
Package commit at writing: 59b928ed (utils/enh_msm, 43 tests pass). Tags: MEASURED / REPORTED / HYPOTHESIS.
Thresholds below are HYPOTHESIS values fixed now; a result that fails a gate is reported as such. No threshold,
feature, temperature, cluster number, lag set or budget is changed after production data are seen; any change is
a dated deviation listed in the report.

## 1. Questions
Q1 Do equilibrium folded/unfolded populations from an MSM built on short runs agree with direct long runs
   of the same model? Q2 Does least-counts adaptive start selection beat non-adaptive starts at equal budget?
Q3 Is the short-run discretisation Markovian (implied timescales flat, Chapman-Kolmogorov passed)?
Q4 Do MSM mean first passage times agree with the direct runs? Final statement: applicable / marginal / not
applicable (rule in section 7).

## 2. System and engine (all MEASURED setup, pilot data under <WORK>/msm/hairpin/pilot_T)
* DNA 18-nt hairpin of examples/HAIRPIN: GCGTTGCTTCTCCAACGC, 6-bp stem (0-based pairs (i, 17-i), i = 0..5), 6-nt loop.
* oxDNA master f36f1f3a CPU build (ringtail <REMOTE_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA, double), `interaction_type = DNA2`,
  `salt_concentration = 0.5`, MD with `thermostat = john` (diff_coeff 2.5, newtonian_steps 103), dt 0.003, verlet lists,
  `refresh_vel = 1` (fresh thermal velocities at every start). Template: examples/hairpin/template_md.in (md5 54879f28...).
* Production temperature **340 K**. Chosen from the pilot (1e7 steps, folded start and unfolded start at 310, 325, 335, 345 K):
  folded start stays folded at 310-335 K (mean stem hb 5.67, 5.44, 5.38), melts at 345 K (0.37 of 6 and 7 % of frames with hb >= 4);
  unfolded start folds only at 310 K (after 6.8e6 steps) and not in 1e7 steps at 325-345 K. So Tm lies between 335 and 345 K;
  340 K is the midpoint. Folding events are rare on the 3e5-step scale of the short runs (that is the point of the test).
* Native reference structure (for the RMSD feature): medoid of the 1449 frames of the pilot run folded_T310 with 6 of 6 stem bonds
  (all 18 nucleotide centres, Kabsch): <WORK>/msm/hairpin/native.conf (md5 7105837e...); mean RMSD of that medoid to the
  other folded frames 0.222 (simulation units; 1 su = 8.518 A).

## 3. Features and discretisation
Per frame: [stem hb count 0..6 (engine `hb_list`, HB energy < -0.1, pairs above), end-to-end distance of nucleotides 0 and 17
(centres of mass, no PBC), Kabsch RMSD of the 18 centres to native.conf]. Frames every 2500 steps; the step-0 frame is dropped.
k-means (k-means++, 3 inits) with 100 clusters on features divided by their std; refit on all frames (<= 50000 random frames) at the
start of every round; MSM on all trajectories at the current assignment. The G3 check showed the engine hb count agrees with an
independent geometric count (Pearson 0.994, 91 % exact; see GO_NOGO_msm.md).

## 4. Campaign (arms at equal budget)
* Shared seed round: 200 runs started from 200 pilot frames (25 per pilot run, pool.json md5 eb4366cf...: folded and unfolded
  starts at 310, 325, 335, 345 K), seeds 1000..1199. Two-sided by construction (E1).
* Four arms, each 9 further rounds x 200 runs, so 2000 runs per arm: `least_counts` (Bowman 2010 even sampling),
  `uniform_states`, `population` (restart from a random frame), `initial` (cycle through the 200 seed start frames; the
  non-adaptive many-short-runs baseline). Every run: 3e5 steps (120 frames), T = 340 K, fresh seed. 6e8 steps per arm.
* Arms run concurrently, 3 workers each (12 processes, `nice -n 19`), plus the 8 direct runs: 20 cores of ringtail <= 24.
* Budget: about 12 core-hours per arm, 32 core-hours direct, about 80 core-hours total (cap of the programme: 5000). No extension.

## 5. MSM analysis (per arm, final data, plus the history at rounds 2, 4, 6, 9 to show convergence)
* Lags 2, 4, 8, 16, 32 frames (5e3 ... 8e4 steps). Implied timescales (first 3) with 100 trajectory bootstraps.
* Analysis lag = the smallest lag in the grid for which M1 and M2 hold; if none, the arm is declared non-Markovian.
* Macro sets from structure, never from the native spread: F = clusters with mean hb >= 4.5, U = clusters with mean hb <= 1.5
  (clusters in between are intermediates). Robustness variants (E6): (F >= 3.5, U <= 2.5) and (F >= 5.5, U <= 0.5).
* Observables: dG_FU = -ln(sum pi_F / sum pi_U) in units of kT (kT = 340/3000 = 0.11333 su); MFPT(U->F), MFPT(F->U) from the
  MSM hitting-time vectors (stationary-weighted over the source set); committors of F, U. Bootstrap 100 resamples of trajectories,
  95 % percentile intervals.

## 6. Direct reference
* 8 runs (4 folded starts, 4 unfolded starts; native.conf and frames of the pilot runs, fresh seeds) at 340 K, 2e8 steps each in
  10 restartable segments of 2e7 steps, observables and configurations every 1e4 steps (20000 frames per run). Directory on ringtail
  <REMOTE_HOME>/oxdna_enh_msm/direct_T340 (script examples/hairpin/direct_run.sh).
* Population: each direct frame is assigned to the nearest cluster of the final discretisation of the same arm (hb, e2e, RMSD are
  all stored), then F/U are the same cluster sets: dG_FU^direct with block bootstrap (blocks of 100 frames) and two-sided agreement
  between folded-start and unfolded-start runs (E1). Secondary: frame-level thresholds hb >= 5 versus hb <= 1.
* Direct kinetics: mean time between first entry into F (hb >= 5) and the next first entry into U (hb <= 1) and vice versa
  (hysteresis sets), over all runs; error = standard error over runs.
* Reference quality gate: the direct reference is usable only if each run shows >= 3 F->U and U->F events on average and the
  folded-start and unfolded-start dG_FU agree within 2 kT; otherwise the comparison is reported as "reference not converged".

## 7. Gates (HYPOTHESIS thresholds)
M1 implied-timescale flatness: for the first two timescales, all lags >= analysis lag within max(15 % of the median, 2 bootstrap SE) of the median.
M2 Chapman-Kolmogorov: `chapman_kolmogorov(..., k_max = 4, z = 3, atol = 0.01)` passes for the two sets of `metastable_sets` and for the F/U sets.
M3 `stuck_report` with F/U sets has no error (>= 10 set-to-set transitions each way at non-overlapping windows of the analysis lag).
M4 dG_FU agreement: |dG_MSM - dG_direct| <= 1 kT and inside the combined 95 % interval, and the MSM interval width <= 2 kT (E4).
M5 robustness: dG_FU at the three threshold pairs agree within 2 kT (E6).
M6 (reported, not a gate): MFPTs within a factor 3 of the direct ones (no literature threshold; A16/A17 give none).
Verdict: **applicable** iff M1-M3 and M4-M5 hold for the least_counts arm; **marginal** iff M4 holds but one of M1-M3 fails (populations
right but the kinetics model is not validated); otherwise **not applicable** (with the failing gate). Q2 is answered by the table of
the four arms (|dG - dG_direct|, interval width, number of F<->U transitions, active-set fraction, populated states); no winner is
declared in advance, ties are reported as ties. Cross-check with the VMMC umbrella lane (<WORK>/vmmc-umbrella/) only if its
result file exists when the analysis is run; otherwise stated as not available.

## 8. Negative controls and tests already run (MEASURED, see GO_NOGO_msm.md)
Unit tests with known T (43 tests): ITS flat in lag, Chapman-Kolmogorov passes for Markov chains (8 seeds) and fails for a hidden-cycle
two-state chain at lag 1 and 2 (8 of 8), a shifted-prediction rule is detected, stuck sets are flagged, adaptive driver beats
non-adaptive starts on a funnel chain (least_counts 0.246 vs population 5.45, initial 6.38, uniform_states 1.16 mean |log10 pi error|).
Real-data negative controls on the pilot runs: one-sided and non-crossing data are flagged.

## 9. RNA2 stage
A separate protocol file (PROTOCOL_msm_rna2.md) will be committed before any RNA2 production run; it depends on the outcome of
this stage and on the feasibility check of the folding time scale.

## Amendment 1 (2026-12-29 15:09 MST), written BEFORE any new data
Reason: the direct reference of section 6 failed its own gate (folded-start vs unfolded-start dG_FU differ by 2.14 kT > 2; 2.5 F->U and
2.0 U->F events per run < 3), so no arm could be judged.

**What was looked at (existing data only).** All 8 runs of 2e8 steps (<REMOTE_HOME>/oxdna_enh_msm/direct_T340, copy of obs.dat in
<WORK>/msm/direct_ext/raw). Frame hysteresis sets F: hb >= 5, U: hb <= 1. Censoring-corrected mean residence times (time spent in
the state / number of exits): tau_F = 6.3e6 steps (20 exits), tau_U = 9.2e7 steps (16 exits). The 2.34e7 U->F time reported earlier is the mean
of completed intervals only and is biased low by censoring. No run has a folded frame in its last quarter (5e7 steps).

**Run length.** One F->U->F cycle is about tau_F + tau_U = 9.8e7 steps, so >= 3 events each way needs about 3e8 steps per run on average; the
same 8 runs are extended to **L = 8e8 steps each** (segments seg10..seg39 of 2e7 steps, about 8 expected events each way per run; direct_run.sh,
unchanged template, seeds (500+i)*100+segment). One further step is allowed, declared now: if the reference gate fails at L = 8e8, extend all 8
runs to L = 1.2e9 (seg40..seg59) and judge once more; after that stop and report "reference not converged". No run is dropped, no burn-in is
discarded, the pooled data are t = 0..L.

**Pass rules: unchanged** (sections 5-7: same cluster sets, thresholds, block bootstrap of 100 frames, M1-M5, reference gate >= 3 events and
two-sided agreement within 2 kT). Reported in addition, NOT a gate: a bootstrap over whole runs (the 100-frame blocks, 1e6 steps, are shorter
than the relaxation time of about 6e6 steps, so the pre-registered interval is probably too narrow).

**least_counts arm.** Extended from rounds 0..8 to rounds 0..17 of 200 runs (4000 runs, 1.2e9 steps), Python driver resumed from state.pkl,
same settings. The verdict rule is applied to the 4000-run arm against the extended reference; the 2000-run arm is also judged against the
extended reference and reported. The other arms stay at 2000 runs (the equal-budget comparison Q2 uses the 2000-run values only).

**Plain MD at 328 K (55 C), exploratory, no gate of this protocol.** Purpose: independent check of the VMMC lane's hairpin (their P(n=6) = 0.765,
ln K(n>=4 vs n<4) = 4.75, i.e. P(n>=4) = 0.99; nearest-neighbour estimate about 0.5). The VMMC lane uses a DIFFERENT model from this protocol:
interaction_type = DNA (oxDNA1), sequence-dependent (use_average_seq = 0, its seq.txt), no salt input; this protocol uses DNA2, average sequence,
0.5 M. Both are run: model V (VMMC's) and model M (this protocol's), each 4 folded + 4 unfolded starts (direct_starts), 5e8 steps each, dt 0.003,
John thermostat, T = 55C. Reported: P(n>=4) and P(n=6) (n = engine hb count of the 6 stem pairs), ln K, run-level bootstrap, folded-start and
unfolded-start sides separately, and the number of F<->U events; if a side has no event the value is reported as not equilibrated.
Note (2026-12-29, before any production data): model V cannot start from DNA2 frames (bonded-distance check fails), so its starts are the
VMMC lane's start_folded.conf (runs F1-F4) and start_unfolded.conf (U1-U4), not direct_starts.

## Amendment 2 (2026-12-29 15:11 MST): M3 transition count, written before any extended data were analysed
Found in code review: stuck_report (C++ and Python) counts a set-to-set transition only when two successive non-overlapping windows are both in a
set and differ. The F and U sets do not cover the state space, so a transition through an intermediate window is lost (existing arms: F->U and
U->F counts 0 or 1 beside thousands of same-set pairs). Correction: unlabelled windows are skipped and a transition is a change of the last
visited set, still at non-overlapping windows of the analysis lag. For sets that cover the state space the two counts are identical. Threshold
(>= 10 each way) unchanged. This correction can only make M3 easier to pass, so every result states M3 under BOTH counts, and the verdict under
both if they differ. Also added (reported, not gates): censoring-corrected residence times of the direct runs (time in the hysteresis state /
number of exits) and a whole-run bootstrap interval of the direct dG_FU.

## Amendment 3 (2026-12-29 15:42 MST): set thresholds are inclusive up to rounding
The F/U sets compare floating-point cluster centres with the thresholds. With an integer feature a cluster whose frames all have the threshold
value (RNA: mean hb >= 4.0) is in or out depending on the last bit (the RNA sets changed with the thread count, 3 vs 1). The comparison now has a
tolerance of 1e-9, which is what ">=" and "<=" in sections 5 mean. The DNA thresholds (4.5, 1.5) are not integers. Found while re-running the RNA2
analyses after Amendment 2; no extended DNA data had been analysed. The RNA2 numbers are recomputed and the change is reported.
