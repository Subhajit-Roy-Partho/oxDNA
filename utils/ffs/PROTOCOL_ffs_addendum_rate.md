# Addendum: why the restart-flux rate and the continuing-flux rate differ (written 2026-12-29, BEFORE the new runs)

Tags: MEASURED / REPORTED / HYPOTHESIS as in PROTOCOL_ffs.md. System: the OXPY_FFS DNA2 reference (pair 20/71, COM distance d).

## What is already known from the S1 raw files (re-analysis, no new data)
* With A = {d > 8} and L0 = {d <= 8}, A is the complement of L0: every crossing of L0 is "first since leaving A", so the counting rule
  cannot change the S1b count. The S1b/S1c flux ratio (1.012e-5 / 2.508e-6) is the number of d = 8 crossings per excursion beyond d = 11.
* S1a stage 0: 48 % of the trials fail within 10 steps (S1b 49 %, S1c 0 %). The trials draw new velocities, so about half start moving back into A.

## Hypotheses
* H1: (restart flux) x (probabilities with A adjacent to L0) is not a rate: a failed trial "returns to A" next to L0 and in the real dynamics
  crosses again many times before the next independent encounter; the restart flux does not count these re-entries.
* H2: redrawing velocities at a crossing configuration is not the FFS ensemble for underdamped Langevin/Brownian-thermostat dynamics
  (velocity memory here is about 1e3 steps): it lowers P(L0->L1) when A is adjacent, so S1b is below the true rate.

## Reference: unbiased MD (no FFS), same input, FFS_MD backend with stop condition nb >= 1
* dt = 0.002: 32 walkers x 6e7 steps; each walker starts from init_conf with new velocities and discards the first 2e6 steps. A bond stops the
  run; the walker is rewound to the start of that chunk (chunk 2e6 steps), time up to the bond counts. d is recorded at EVERY step.
* dt = 0.001 (time-step check): 24 walkers x 5e7 steps, warm-up 4e6.
* Definitions, computed from the d record: A-labelled time = since the last d > a_A, not after the last first hit of the final level; a hit of
  level X is counted the first time d <= X after A. For a_A = 8 (S1a, S1b) and a_A = 11 (S1c): flux to L0, R2 = rate of first hits of d <= 3,
  R3 = rate of first hits of d <= 2, and the direct stage probabilities n(L1)/n(L0), n(L2)/n(L1), n(L3)/n(L2).
  (The FFS L3 also includes nb >= 1 at d > 2; a bond needs a COM distance near 1.2, so this is neglected.)
* Errors: jackknife over walkers. Fewer than 20 reference events for a quantity: reported, no verdict.

## Pass rules (fixed now)
* z = ln(x / ref) / sqrt(rel_se_x^2 + rel_se_ref^2); "agrees" if |z| <= 2.5.
* For each of S1a, S1b, S1c: flux x prod P up to L2 and up to L3 against the reference R2, R3 with the same a_A (FFS errors: replica/bootstrap,
  propagated). H1 is supported if S1a is below the reference by more than a factor 3 with |z| > 2.5.
* H2: supported if S1b P(L0->L1) disagrees with the direct reference value (a_A = 8).
* Arm K (velocities kept): stages 0-2 from the S1b flux pools with refresh_velocities = false, trials per replica 1500, 1000, 1000 (as S1b), new
  seeds. K passes if each P(Li->Li+1) and the product up to L3 agree with the direct reference.
* Exact toy: restart flux (Python run_flux_restart) agrees with the exact 1/MFPT within 4 se; exact continuing rate equals the quasi-stationary
  decay rate to 2e-3 with A adjacent and with A separated; the exact restart rate with A adjacent differs from it by more than a factor 2.
* Output interval (from the dt = 0.002 record, strides 1, 10, 100, 1000): flux may depend on the stride; R2 (a_A = 11) is "stride independent up
  to 100" if it stays within 10 % of stride 1.
* Time step: R2 per unit time (a_A = 11) at dt = 0.001 and 0.002 agree (z rule).
* S1a P4: complete S1a stage 3 to 8000 trials per replica (the number PROTOCOL_ffs.md had pre-registered; 4000 were analysed). Same pools and
  seeds. Verdict on the new total against 0.001535 +- 0.000088: |z| <= 2.5 (linear z, se = bootstrap over starting configurations). The first
  4000 (13/16000, z = -3.0) stay in the record.
* No further arm is added after seeing results without a dated amendment below.

Budget: <= 300 CPU core-h, <= 5 GPU-h.

## Amendment 1 (2026-12-29, after the exact toy, before any oxDNA reference result)
Two of the toy criteria above FAILED as written: (i) with A adjacent the exact continuing FFS rate is 1.0072 x the quasi-stationary rate
(criterion 2e-3), because a B hit rewinds the walker to the boundary A state (bias of the order of its committor; 0.9995 with A separated);
(ii) the exact restart rate is low by a factor 1.53, not more than 2 (a 1D nearest-neighbour walk re-crosses little). The tests now assert
the measured behaviour (tolerance 1e-2 and factor > 1.4). The toy shows the direction and mechanism of H1; it says nothing about its size in oxDNA.

## Amendment 2 (2026-12-29, before the run): RNA2 CUDA versus CPU
Plain MD (sim_type = MD), RNA2, two systems: dsrna8 (the FFS_MD_RNA2 test, 20 C) and the TAR hairpin (330 K, folded start). 8 seeds per backend
and system, 2e6 steps, energies every 1000 steps, first 2e5 steps dropped. Quantity: mean potential energy per nucleotide of each run.
Pass: |mean_CUDA - mean_CPU| / sqrt(se_CUDA^2 + se_CPU^2) <= 2.5 (se over seeds) for both systems. CUDA has mixed precision and another
thermostat stream, so only the statistics are compared. This checks the force field on the GPU, not FFS (which is CPU only).

## Results (2026-12-29; raw files and `compare.py`, `p4.py` in <WORK>/runs/ffs/rate/, MEASURED)
Unbiased reference (T = 1.86e9 counted steps, no bond formed), rate to d <= 2 per step: 1.633e-7 +- 1.2e-8 (A: d > 8), 1.460e-7 +- 1.0e-8 (d > 11).
| arm | flux / ref | P1 / ref | P2 / ref | P3 / ref | rate to d<=2 / ref (z) | verdict |
|---|---|---|---|---|---|---|
| S1a restart flux, new velocities | 0.158 | 0.21 | 0.52 | 0.61 | 0.011 (-33) | H1 supported |
| S1b continuing, A d>8, new velocities | 0.98 | 0.36 | 0.65 | 0.72 | 0.16 (-14) | H2 supported |
| S1c continuing, A d>11, new velocities | 1.00 | 0.72 | 0.77 | 0.75 | 0.42 (-10) | biased |
| K: S1b pools, velocities kept | 0.98 | 0.96 | 0.92 | 0.99 | 0.87 (-1.3) | passes |

* Counting rule on the reference trajectories: all d = 8 crossings / first-since-leaving-A crossings = 4.1 (A d > 11), 6.8 (d > 14), 10.3 (d > 17).
* Output interval: flux (A d > 8) x0.998, 0.92, 0.58 at strides 10, 100, 1000; R2 (A d > 11) x1.000, 0.989, 0.914: passes.
* Time step: R2 per time unit (A d > 11) 1.60e-4 +- 1.4e-5 (dt .001) and 1.44e-4 +- 0.65e-5 (dt .002), z = 1.05: passes.
* S1a P4 at 8000 trials per replica: 26/32000 = 8.1e-4; z = -3.6 (bootstrap), -3.2 (replica spread): NOT reproduced. One trial (replica 1) is a
  timeout, stopped by hand with SIGTERM after 2.5e7 steps (presumably a partly bound pair that neither leaves nor bonds the listed pair);
  counted as failure, as success P4 would be 8.4e-4. A watchdog added during the run also ended one freshly started trial by mistake; that
  record was removed and the trial rerun with the same seed (failure after 50903 steps).
  MD and FFS_MD give the same DNA2 energies for 2e4 steps.
* CUDA/CPU RNA2: dsrna8 -1.4217 +- 0.0043 vs -1.4298 +- 0.0023 (z = 1.67); TAR z = -0.92: both pass. The TAR test has no power (runs split between two basins).
* Cost: about 271 core-h, 0.3 GPU-h.
