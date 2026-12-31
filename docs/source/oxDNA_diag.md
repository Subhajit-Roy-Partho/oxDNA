# oxDNA_diag: equilibrium-confirmation diagnostics

`oxDNA_diag` is a standalone command-line tool that answers the question "has this enhanced-sampling or long simulation
run reached equilibrium, and can its free energy be trusted?". It reads the output files that oxDNA simulations
produce (observable time series, VMMC histogram files, window-exchange logs), runs a fixed set of convergence checks and
reports a pass / fail verdict for each of nine pre-registered gates, with the numbers behind every verdict. It needs no
Python, no oxpy and no simulation library at run time.

It is built together with oxDNA (target `oxDNA_diag`, binary `bin/oxDNA_diag`) but does not link against the simulation
code, so it can also be copied and compiled on its own (`g++ -std=c++14 -O2 -pthread src/Diag/*.cpp`).

```{warning}
Convergence cannot be certified, only falsified. A result that passes every gate has survived the checks listed here, nothing
more. All numeric thresholds are hypotheses chosen before any production data were seen
(`utils/enh_diag/PROTOCOL_diag.md`); some of them reject correct runs too often (see [Calibration](#calibration)).
```

## Building and testing

```bash
cd build && cmake .. && make oxDNA_diag oxDNA_diag_test
make test_diag                 # unit tests: agreement with the Python reference and negative controls
./bin/oxDNA_diag task=selftest # five-second sanity check of the installed binary
```

`oxDNA_diag` is compiled without `-ffast-math` (the code relies on NaN and infinity semantics); the CMake target takes care of
this. The only dependency is the C++ standard library (`std::thread`).

## Usage

```bash
oxDNA_diag input_file [key=value ...]
```

The input file uses the usual oxDNA syntax (`key = value`, `#` comments, comma-separated lists). Command-line `key=value`
pairs override the file. The result is written as JSON (`output = file.json`, default standard output); the gate verdicts are
also printed in plain text on standard error. Keys that are set but never read are reported as warnings (they are usually typos).
Common keys: `task`, `output`, `threads` (default 1; used for per-window analyses, the solvers and the bootstrap).

### Tasks

| `task` | purpose |
|---|---|
| `timeseries` | one or several chains of an observable: integrated autocorrelation time, effective sample size, Chodera burn-in, block-averaging plateau, half-drift test, split R-hat |
| `windows` | independent umbrella windows (one observable file per window): WHAM, MBAR, overlap, free-energy profile, delta-G with threshold scan and Bayesian bootstrap |
| `umbrella` | window-exchange runs with at least two independent starts on each side of the transition: every gate E1 to E9 |
| `histogram` | oxDNA VMMC histogram file (`last_hist.dat`): unbiased profile, delta-G threshold scan |
| `markov` | discrete trajectories: count matrix, detailed-balance residual, Chapman-Kolmogorov test |
| `committor` | shooting results: committor-histogram tests |
| `toy_exchange` | writes four exchange logs of a toy double well plus a ready-to-run input file (for trying the tool and for benchmarks) |
| `selftest` | toy-system checks including the negative controls |

### Input files

All data files are plain text, `#` starts a comment line.

* **time series / observable files**: whitespace- or comma-separated columns, for example the output of an oxDNA observable
  (`step value ...`). Keys: `series_files` (list), `column` (0-based, default 1), `skip` (rows dropped, default 0).
* **VMMC histograms** (`last_hist.dat`, `traj_hist.dat`): lines `index weighted_count reweighted_count ...` (one-dimensional).
  Key `histogram_file`; `q_fold`, `dg_offsets` for the delta-G scan.
* **exchange logs**: one line per block, `block x_0 ... x_{K-1} a_0 ... a_{K-1}` where `x_w` is the coordinate of the
  configuration in window `w` at the end of the block before the swap step and `a_w` the replica that sits in window `w`
  after the swap step; replicas start in window = replica index. An optional header `# parity_start = 1` gives the parity of
  the first swap round (pairs `k` with `(block + parity_start) % 2 == k % 2` are attempted). Swap trials and outcomes are
  reconstructed from the assignment, so no extra bookkeeping is needed.
* **discrete trajectories**: integers (state indices), whitespace separated. Keys `dtraj_files`, `lag`, `n_states`.
* **shooting results**: `successes shots` per configuration. Key `shots_file`.

### `windows` and `umbrella` keys

| key | meaning |
|---|---|
| `window_files` (`windows`) | one observable file per window |
| `exchange_logs`, `exchange_sides`, `exchange_labels`, `exchange_seeds` (`umbrella`) | lists of equal length: log file, side of the start (any two labels, e.g. `folded`, `unfolded`), set label, seed (omit the seeds and E1 fails with "seeds not recorded") |
| `bias_centers` or `bias_center_start` + `bias_center_step` | centres of the harmonic windows `u_k(x) = kappa_k (x - c_k)^2 / 2` (reduced units, i.e. in kT) |
| `bias_kappa` | stiffness, one value or one per window |
| `bin_lo`, `bin_hi`, `bin_width` | uniform bins of the coordinate for WHAM/MBAR (integer coordinates: bins centred on the integers) |
| `q_fold`, `q_fold_from_structure` | threshold separating the folded state; the second key must be `true` only if the threshold was defined from the structure and never from the native-start spread |
| `state_lo`, `state_hi` | structure-defined boundaries of the two end states, used for round trips in coordinate space |
| `dg_offsets` | offsets of the threshold for the robustness scan (default -2, 0, 2) |
| `bootstrap_draws`, `bootstrap_seed` | Bayesian bootstrap (default 200 draws) |
| `committor_file`, `committor_mode` | optional shooting results for gate E7 (`ts_slice` or `flat`) |
| `known_answer_reproduced`, `wrong_rule_detected` | optional control flags for gate E9, supplied by the validation run of the method |
| `calibrated_thresholds` | `true` selects the proposed multiplicity-corrected thresholds instead of the pre-registered ones |

## What is computed

**Time series.** Integrated autocorrelation time with Sokal's automatic window (smallest `M` with `M >= 5 tau(M)`), the
effective sample size `N / tau`, block averaging with a plateau rule, Chodera's equilibration detection (the start `t0` that
maximises the number of effective samples, searched on at most 100 points of the first half of the run), the difference
between the two halves of the post-burn-in series, split R-hat (classic, rank-normalised bulk and folded), the two-sided
agreement test between chains started from opposite sides (difference of means in standard errors, Kolmogorov-Smirnov distance,
Jensen-Shannon divergence).

**Free energies.** WHAM and MBAR share one Newton solver for the convex dual (no iteration counts to tune; the solver reports
convergence and whether the windows overlap into one connected set). The overlap matrix of MBAR, delta-G for a threshold and
its robustness against shifting the threshold, and a Bayesian bootstrap (Dirichlet weights over blocks of each window series,
block length twice the autocorrelation time) for the delta-G interval. The bootstrap draw index seeds its own random stream, so
results do not depend on the number of threads.

**Window exchange.** Swap acceptance per pair after the burn-in, round trips of every replica **in coordinate space** between
the two structure-defined end states (round trips in window-label space are reported only for comparison, they are an artefact
of the early, nearly always accepted swaps), and a swap-rule check that recomputes `min(1, exp(lr))` for every executed swap
trial and compares it with the outcome. A wrong swap rule (always accept, sign flipped, a missing bias term) is detected with
|z| in the tens to hundreds.

**Markov and committor checks.** Chi-square screen of the count matrix for detailed balance (it detects cycles; on a one-dimensional
chain the counts are symmetric whatever the rates), Chapman-Kolmogorov test, committor distribution peaked at 1/2 for shooting
from a transition-state surface, flatness for the transition-path ensemble, BIC screening of candidate coordinates.

### The gates

| gate | requirement (pre-registered thresholds) |
|---|---|
| E1 | at least two independent starts with recorded seeds on each side; per window, the means of the two sides agree within 2 standard errors and the KS distance is at most 0.2, in at least 90 % of windows |
| E2 | burn-in by Chodera detection (no window at the search limit); half-drift of every window at most 1 standard error |
| E3 | per window ESS >= 50 and run length >= 20 tau; every bin used for a free energy has >= 50 samples on the series thinned by 2 tau |
| E4 | block-averaging plateau for every window mean; 95 % bootstrap interval of delta-G at most 2 kT wide |
| E5 | profiles differ by at most 2 kT between halves and between seeds; WHAM and MBAR delta-G within 0.5 kT; neighbouring-window overlap >= 0.03 |
| E6 | delta-G at threshold -2, 0, +2 within 2 kT, all defined; threshold defined from the structure |
| E7 | committor test (>= 50 shots per configuration) or BIC screening supports the coordinate |
| E8 | exchange: median swap acceptance >= 0.2, no pair below 0.05, >= 2 coordinate-space round trips for every replica, swap rule correct |
| E9 | known answer reproduced on the control system and a deliberately wrong rule detected |

A gate with missing input is "not evaluated" and prevents an overall pass. A failure is reported as "inconclusive, with the
numbers", never as a free energy.

### Calibration

On 32 independent, correct, stationary toy runs the pre-registered thresholds pass 3 % of the sets (E2, the half-drift test
with a one-sigma cut applied to every window, is the main cause; E1 and E4 add a few percent through multiplicity). The
proposed `calibrated_thresholds = true` (E1 z <= 3, E2 z <= 3, E3 and E4 fractions of 0.8) pass 97 % of the same sets while
every negative control and the failed earlier umbrella data still fail. Which set to use is a decision for the project owner;
see `utils/enh_diag/PROTOCOL_diag.md`, amendment A4.

## Example

```bash
oxDNA_diag task=toy_exchange toy_prefix=demo toy_windows=13 toy_blocks=3000
oxDNA_diag demo.in threads=4 output=demo.json
# negative control: logs made with a deliberately wrong swap rule must fail E8 (swap-rule check)
oxDNA_diag task=toy_exchange toy_prefix=bad toy_rule=sign_flip
oxDNA_diag bad.in
```

The text report on standard error lists, for every set, one line per gate:

```text
E2 FAIL  windows with half-drift z <= 1.0: 0.77 < 1.00
E3 PASS
E8 FAIL  coordinate-space round trips = 1 < 2
```

## Validation and performance

The tool is a port of the Python reference implementation `utils/enh_diag` (numpy/scipy), which is kept as the oracle.
`make test_diag` checks, with the tolerances stated in `test/Diag/test_diag.cpp`, that the C++ results equal the Python results
on the same data (autocorrelation, Chodera, block averaging, R-hat, WHAM, MBAR, overlap, exchange diagnostics, detailed balance,
Chapman-Kolmogorov, committor tests to 1e-6 or better) and that every negative control still fires. `test/Diag/compare_python.py`
compares the full JSON of an `umbrella` run with the Python gate evaluation; on the twelve failed earlier umbrella sets of the
review all 264 comparisons agree. Random numbers differ from numpy's, so the bootstrap interval is compared loosely and toy
generators are compared statistically.

Measured speed (same machine, one Python process versus `oxDNA_diag`, 200 bootstrap draws, wall-clock time of the complete
`umbrella` analysis including file reading):

| data set (4 sets x windows x blocks) | Python (1 process) | `oxDNA_diag` 1 thread | 2 threads | 4 threads | speed-up over Python (1 / 4 threads) |
|---|---|---|---|---|---|
| failed earlier umbrella, 1KIS stock (4 x 11 x 40,000) | 38.6 s | 10.2 s | 6.5 s | 3.9 s | 3.8 x / 10.0 x |
| 1KIS v1.1 (4 x 11 x 40,000) | 40.2 s | 10.5 s | 7.3 s | 3.9 s | 3.8 x / 10.3 x |
| 1L2X v1.1 (4 x 8 x 40,000) | 33.3 s | 9.9 s | 4.7 s | 3.0 s | 3.4 x / 10.9 x |
| synthetic double well (4 x 16 x 100,000, 150 MB of logs) | 229 s | 27.1 s | 18.4 s | 9.1 s | 8.4 x / 25 x |

The machine was shared (load 6 to 9 from other users), so the thread scaling is a lower bound (parallel efficiency at 4 threads
66 to 75 %). The time is dominated by the Chodera equilibration scan, which needs an autocorrelation time for each of 100
candidate start times of every window series; the C++ code sums the first 256 lags directly (most series), and otherwise uses a
real-input FFT padded only as far as the needed lags. The first, unoptimised C++ version (complex FFT of length 2N, 1 thread)
needed 47 s on the 1L2X data, slower than Python (numpy's FFT is very good); the profile showed 95 % in the autocorrelation
routines, and the changes above give 9.9 s. Results are identical to the reference (264 of 264 comparisons on the R1 data).
