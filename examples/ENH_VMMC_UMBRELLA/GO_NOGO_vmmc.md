# GO_NOGO_vmmc.md : go/no-go record, lane VMMCUMB (branch enh/vmmc-umbrella)

Each step needs a recorded decision before the next one starts. Entries are dated and appended; none is edited
after the decision it records. Protocol: PROTOCOL_vmmc.md (committed first).

## Checklist template per production set (S1, S2, S3, S4)
G1 engine smoke test on the system at its real input (exit 0, histogram written, no energy-check exception)
G2 OP bookkeeping: internal OP state (energy.dat) equals the from-scratch `order_parameters` series (0 mismatches)
G3 tool tests with negative controls pass (`python3 utils/enh_vmmc/tests/test_*.py`)
G4 reference computed independently and cross-checked (NN code vs Biopython, ViennaRNA)
G5 weights frozen after A1 adaptation; validation round (data discarded): all states visited from both sides,
   min/max biased count >= 0.05
G6 two-sided starts exist and are verified to lie in the intended state (OP of the start frame)
G7 budget and core cap respected (<= 16 processes, nice 19)

## 2026-12-28 pre-production status (before any production data)
* G1 S1 (B1 at 72 C, 2e5 steps): exit 0, last_hist.dat written, check_energy_every without exception. MEASURED.
* G2 S1: 201/201 samples of the internal OP state equal the from-scratch order_parameters value (2e5 steps).
  MEASURED. (Repeated on all production runs; any mismatch is a no-go for that run.)
* G3: utils/enh_vmmc/tests/test_nn_models.py (3 tests) and test_vmmc_tools.py (6 tests) pass. MEASURED.
* G4: NN duplex code equals Biopython DNA_NN3 Tm to 0.01 K on three sequences; hairpin reference from ViennaRNA 2.7.2.
* G6: B1 start_dissoc.conf: min COM distance between strands 7.67 su (state 0 at step 0); start_assoc.conf: state 7 at
  step 0. B3 start_unfolded: state 0 at step 0; start_folded: state 6 (funnel pilot at 40 C).

## 2026-12-28 (later) findings that change the pre-production procedure (recorded before S2 production)
* F1 Iterative global flat-histogram adaptation (`adapt_weights.py`) does NOT converge for these systems: the
  dissociated/unfolded sides stay in state 0 (association/nucleation is rare, S0_NOTE M3), so the relative weight
  of state 0 is never learned. Replaced (rule A1 unchanged: data discarded) by (a) a ladder of driven two-state windows
  that makes a frame pool in every state from BOTH sides (`ladder_pool.py`), (b) overlapping windows {k,k+1} with hard walls
  and in-window flattening, then WHAM over all window runs -> global flat weights (`window_adapt.py`). `adapt_weights.py`
  stays in the tree as the documented failed first attempt.
* F2 G5 as written (min/max biased count >= 0.05 per side in a 5e5-step validation round) is not reachable because the
  0<->1 crossing is slow even for the 18-nt hairpin (validation, T = 55 and 61 C, 2 seeds x 5e5 steps: folded side
  never reaches state 0; unfolded side spends 60 % of its samples in 0). AMENDMENT A-G5: the validation round must visit
  every state in the union of both sides (met: all 7 states at both temperatures); flatness and crossing are then
  judged by the production gates E1/E3 (round trips are counted there). Budget: S2 runs 3e7 steps each, S1 may need more
  (decision after the first S1 chunks, by dated amendment).
* F3 C++ port started (owner instruction, COMMON.md section 8): `vmmc_farm` (this branch, utils/enh_vmmc/cpp) farms
  the S2 validation and production runs; `vmmc_wham` is the analysis port with an acceptance test against the Python
  reference on 48 window runs (max relative diff of p 2.9e-8, tau_int 3.2e-8, MBAR-WHAM 7e-9).

## 2026-12-28 GO for S2 production at T = 55 and 61 C (B3 hairpin)
Frozen weights md5: weights_T55.txt 92d28d78a9fe50f3fb6064acc62ee88e, weights_T61.txt 164bec1efc1404be53662961e2d32e3f
(from window_adapt.py, pre-production data discarded). Starts: start_folded.conf 4f887b22..., start_unfolded.conf e813bb05....
Design: 3 seeds (11, 12, 13) x 2 sides, 3e7 steps per run (15 chunks of 2e6), equilibration_steps 2e6 for the C++
histogram, farm `vmmc_farm run camp_prod_T55_61.txt` (6 workers, nice 19). Temperatures 49 and 67 C follow when their
weights exist (same design). G1-G4, G6, G7 hold (see above); G2 is re-run on every run in the analysis.

## 2026-12-28 GO for S1 production (B1 duplex), automatic chain
Decision recorded BEFORE the S1 weights exist: production for each temperature (72, then 66, then 78 C) starts
automatically when its window weights are written (`chain_prod.sh`; md5 of weights and start files are appended to
`prod_logs/md5.txt` at the start of each farm, and are copied into the REPORT). Design: 3 seeds (11, 12, 13) x 2 sides
(assoc: start_assoc.conf = state 7; dissoc: start_dissoc.conf = state 0, strands 7.67 su apart) per temperature,
3e7 steps per run (15 chunks), 4 workers per farm. Gates as PROTOCOL. The pre-registered single extension (A5: doubling of
the run length when E3 is the only failing gate) applies. If the first chunks show that the two sides never meet
(no round trips between state 0 and state >= 1), that is a result (E1/E3 fail), reported as such; the fall-back to
overlapping windows named in PROTOCOL 3.1 is then taken by a dated amendment.
The weights come from `window_adapt.py` on 8 windows {k, k+1}; a known weakness is that the relative weight of
state 0 versus state 1 rests on rare 0<->1 crossings in the pre-production windows (S0_NOTE M3); production tests it.

## 2026-12-28 (night) results of the first production sets and the decision for the next steps
* S2 (T = 55, 61 C) and S1 (T = 66, 72, 78 C) finished all 15 chunks (30 runs, 3e7 steps each). G2: 180450 samples of the
  internal OP state compared with the from-scratch series: 0 mismatches. MEASURED.
* S1 FINDING: in the 18 B1 runs state 0 (unbound) is practically never visited: 2 of 18 runs start in state 0 and leave it
  (one event each), no run returns to state 0. The weights (window pilot) make states 1..8 flat (6000-9000 samples each) but the
  relative weight of state 0 is wrong by a large factor, so P(0) (hence K and Tm) is NOT measured. E1/E3 fail for the unbound
  state; E9 for S1 is NOT evaluated (no number is reported for K). Decision A-S1: pre-production link study of the {0,1}
  window (weights w(0)=1, w(1)=R for R = 10, 1e3, 1e5, 2e7 steps from both states, T = 72 C), then new global weights and a repeat of
  the S1 production (pre-registered extension of the weights, not of the analysis rule).
* S2 FINDING: states 1..6 are sampled two-sided and flat; state 0 is visited by 1 of 6 runs at 55 C and 4 of 6 at 61 C
  (same weakness, but state 0 carries 0.3 % / 8 % of the probability, so the folded/unfolded split n >= 4 vs < 4 is
  governed by states 1-6). Preliminary gates: see REPORT. The half-point P(n = 6) = 1/2 lies above 61 C (P(6) = 0.658 at 61 C), so the
  bracket needs T >= 67 C: decision A-S2: production at 67 and 73 C with the same design (weights_T67 exists; T73 by
  window_adapt), plus 49 C is dropped (both 55 C and 61 C are already above the NN half-point).

## 2026-12-28 (end of session) NO-GO for S3 and S4 production
E9 is not passed for S1 (not evaluable: unbound state unsampled) nor for S2 (half-point of the simulated hairpin above 61 C against
54.8 C for the NN model, bracket pending); by PROTOCOL rule A4/E9 the RNA2 productions (B2 duplex, 2KOC, 1KIS, 1ZIH) are
therefore not started. Prepared and checked without production data: inputs, OP files, start states (see REPORT section 5),
protocol amendments A-S3/A-S4. Running pre-production/production at the end of the session: B1 link study (T72), B3 T67 and T73.

## 2026-12-30 round 2 results (amendments A-R2, A-R3b, A-R4, A-R5, A-R6 in PROTOCOL_vmmc.md)
* Cause of the round-1 duplex failure: state-0 weight about 16-fold too small (weights, not the engine). With the
  (bond, mindistance) weights every run of B1 and B3 passes between state 0 and the full state at least 30 times.
* B1 (E9): Tm 70.7 C [70.5, 70.9] against SantaLucia 1998 (0.5 M) 71.3 C: within 5 K, PASS. K at 72 C agrees with
  the unbiased 14 su box runs (1.1 SE; weak test, SE 0.39 in ln units). One gate fails marginally: E2 at 78 C, z 2.03.
* B3: P(n>=4) = 1/2 at 69.2 C; pre-registered E9 (P(n=6) = 1/2 against ViennaRNA, 8 K): about 65.3 C (extrapolated)
  against about 54.8 C, FAIL, stays on record. Proposed A-R3b reference (SantaLucia-Hicks, primer3, 69.8 C): PASS,
  not adopted. E1 fails at 73 C (z 4.9).
* Independent references for B3: unbiased VMMC agrees at 67 C (18 runs, 1.6 SE; the first 6 runs gave 3.4 SE) and
  70 C. john-thermostat MD at dt 0.005 disagrees (3.9 SE from the Langevin MD); Langevin MD at dt 0.003 agrees at
  70 C (0.7 SE).
* RNA2 production (S3, S4): still NO-GO. The pre-registered E9 is not passed for B3 and not all E gates pass; it needs
  the lead's decision on A-R3b.

## 2026-12-30 (later): owner decision
A-R3b adopted (A-R7 in PROTOCOL_vmmc.md). B3 E9: PASS under the adopted reference, FAIL under the pre-registered one.
E1 at 73 C still fails, so not all E gates pass; RNA2 production has not been started.
