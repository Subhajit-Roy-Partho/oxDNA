"""enh_diag: equilibrium-confirmation diagnostics for enhanced-sampling results (oxDNA-ENH programme, lane DIAG).

numpy/scipy only.  Pre-registered thresholds and conventions: PROTOCOL_diag.md (all HYPOTHESIS).

    timeseries   tau_int / ESS, block averaging, Chodera equilibration, split R-hat, two-sided and drift tests
    freeenergy   WHAM, MBAR, overlap matrix, delta-G with threshold scan, Bayesian bootstrap
    exchange     window-exchange logs: acceptance, round trips in coordinate space, swap-rule check
    markov       count matrices, detailed-balance residual, Chapman-Kolmogorov
    committor    committor histogram tests and BIC screening
    gates        evaluate_gates(): E1-E9 pass/fail from a results dict
    assess       raw umbrella-exchange logs -> results dict -> verdicts
    toy          system B8: double well with analytic answers, samplers, FFS, Markov chains
    replay       loader and runner for the R1 earlier-run umbrella data (regression)

Import:  sys.path.insert(0, '<repo>/utils'); import enh_diag

Quick start for the other lanes
    well = enh_diag.toy.DoubleWell(v0=6.0)                   # exact p(x), mfpt, ffs_exact(), kramers_rate()
    log, st = enh_diag.toy.window_exchange(well, centers, kappa, n_blocks, steps, seed)   # ExchangeLog
    enh_diag.exchange.swap_rule_check(log, enh_diag.toy.harmonic_u(centers, kappa), burn)  # is the swap rule right?
    enh_diag.timeseries.tau_int(x).ess, .detect_equilibration(x).t0, .block_average(x).plateau
    enh_diag.freeenergy.wham(counts, u), .mbar_from_histograms(counts, u), .delta_g_scan(p, q, q_fold)
    cell = enh_diag.assess.UmbrellaCell(...); out = enh_diag.assess.assess_cell(cell)   # E1-E9 verdict per set
    enh_diag.gates.evaluate_gates(results_dict)               # pure evaluator, see its docstring for the schema
Tests: python -m pytest utils/enh_diag/tests  (R1 replay tests need the R1 data, see replay.py).
"""
from . import assess, committor, exchange, freeenergy, gates, markov, timeseries, toy  # noqa: F401
from .gates import DEFAULT_THRESHOLDS, evaluate_gates, format_report  # noqa: F401

__version__ = "0.1.0"
