# VMMC umbrella tools (utils/enh_vmmc/cpp)

Two stand-alone C++ programs, built together with oxDNA (`make` creates `bin/vmmc_wham` and `bin/vmmc_farm`).
They need neither Python nor oxpy at run time. A Python reference implementation of the same algorithms lives in
`utils/enh_vmmc/*.py` and is the oracle of the tests (`utils/enh_vmmc/tests/compare_cpp_python.py`,
`test/RNA/RNA2_VMMC_UMB/check_umbrella.py`).

## Background: what native VMMC umbrella sampling does

With `umbrella_sampling = 1` every trial move is accepted with the extra factor `weight(new state)/weight(old state)`,
so the run samples `p_biased(s) ~ p(s) w(s)` for the order-parameter state `s` (`bond` = number of formed pairs
of a list, `mindistance` = binned smallest base-base distance). Weights are plain acceptance factors: 0 is a hard wall,
and flat-histogram weights are `w ~ 1/p`. The unbiased `p(s)` is recovered by WHAM; the time series of the state
and of the weight is the last two columns of `energy.dat`.

## vmmc_farm

`vmmc_farm run campaign.txt` runs many windows/seeds as chunks of `chunk_steps` steps (restartable: a finished chunk has a
`done` file), keeps at most `workers` oxDNA processes alive, pins process k to the k-th entry of `cores`, runs them
with nice 19, and writes a from-scratch `order_parameters` series (`check_every`) next to the internal one so that
the incrementally tracked order parameter can be verified. `vmmc_farm make-op out.txt name 0-15 1-14 ...` writes a
`bond` order-parameter file from particle-index pairs (use PDB-derived pair lists for RNA); `vmmc_farm make-weights out.txt n lo hi`
writes flat weights with hard walls outside `[lo, hi]` (window runs). Key reference: header of `vmmc_farm.cpp`.

## vmmc_wham

`vmmc_wham input` reads the runs listed in the input (`run = name side seed weights_file energy.dat ...`) and prints the
state probabilities (WHAM over all runs, each with its own weights), the equilibrium constant or folding free energy
for the thresholds given, and the gates of the lane protocol: E1 (two sides agree), E2 (halves), E3 (effective
samples), E4 (bootstrap interval and block plateau), E5 (halves, MBAR against WHAM), E6 (threshold robustness).
Burn-in is detected per run (Chodera 2016); errors are circular block bootstrap with blocks of at least 2 tau_int.
Key reference: header of `vmmc_wham.cpp`.

## Related VMMC keys

`check_ops_every`, `allow_zero_weight_start`: see `breaking_changes.md` (section VMMC umbrella sampling).
