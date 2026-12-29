#!/usr/bin/env python3
"""Generate the reference data of the C++ tests with the Python implementation (utils/enh_diag), the reference oracle.

Writes into reference/: data files (series, WHAM tables, an exchange log, a discrete trajectory, shooting results) and
reference/reference.txt with the Python results in `key = v1, v2, ...` form (read by the C++ tests with the same parser as
the tool's input files).  Run:  python3 make_reference.py   (needs numpy, scipy and utils/enh_diag from this repository)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "utils"))
sys.path.insert(0, str(HERE.parents[1] / "utils" / "enh_diag" / "tests"))
from conftest import ar1  # noqa: E402
from enh_diag import assess, committor, exchange as ex, freeenergy as fe, markov, timeseries as ts, toy  # noqa: E402

out = HERE / "reference"
out.mkdir(exist_ok=True)
ref = {}


def put(key, val):
    if isinstance(val, (list, tuple, np.ndarray)):
        ref[key] = ", ".join("%.17g" % float(v) for v in np.ravel(val))
    else:
        ref[key] = "%.17g" % float(val)


def save_cols(name, *cols):
    np.savetxt(out / name, np.column_stack(cols), fmt="%.17g")


# ---- time series: AR(1) with a planted transient, plus chains for R-hat and two-sided tests
n = 3000
x = ar1(n, 0.9, 11) + 6.0 * np.exp(-np.arange(n) / 150.0)
save_cols("series_transient.txt", np.arange(n), x)
t = ts.tau_int(x)
put("tau", t.tau); put("tau_window", t.window); put("tau_found", t.window_found); put("tau_reliable", t.reliable); put("ess", t.ess)
e = ts.detect_equilibration(x)
put("chodera_t0", e.t0); put("chodera_g", e.g); put("chodera_neff", e.neff); put("chodera_at_limit", e.at_limit)
y = x[e.t0:]
b = ts.block_average(y)
put("block_sem", b.sem); put("block_nblocks", b.n_blocks); put("block_plateau", b.plateau)
put("block_spread", b.spread if b.spread is not None else float("nan")); put("block_tol", b.tolerance if b.tolerance is not None else float("nan"))
d = ts.drift_test(y)
put("drift_z", d["drift_z"]); put("drift_mean_first", d["mean_first"]); put("drift_sem_second", d["sem_second"])
put("sem_ess", ts.sem_ess(y))
chains = [ar1(2000, 0.7, 100 + i) + (0.8 if i == 3 else 0.0) for i in range(4)]
for i, c in enumerate(chains):
    save_cols("chain%d.txt" % i, c)
r = ts.split_rhat(chains)
put("rhat", r["rhat"]); put("rhat_classic", r["rhat_classic"]); put("rhat_bulk", r["rhat_bulk"]); put("rhat_folded", r["rhat_folded"])
tw = ts.two_sided_test(chains[:2], chains[2:])
for k in ("mean_a", "mean_b", "sem_a", "sem_b", "z", "ks", "ks_noise95", "jsd", "rhat", "ess_a", "ess_b"):
    put("twosided_" + k, tw[k])
put("twosided_agree", tw["agree"])
put("ks_chain0_chain3", ts.ks_distance(chains[0], chains[3])); put("jsd_chain0_chain3", ts.jsd(chains[0], chains[3]))
stuck = [np.full(500, -1.0) + 0.01 * ar1(500, 0.5, 1), np.full(500, 1.0) + 0.01 * ar1(500, 0.5, 2)]
rs = ts.split_rhat(stuck)
put("stuck_rhat", rs["rhat"]); put("stuck_rhat_classic", rs["rhat_classic"])

# ---- WHAM / MBAR on independent windows of the double well
well = toy.DoubleWell(v0=6.0)
centers = np.arange(-1.6, 1.601, 0.4)
kappa = 20.0
edges = np.arange(-2.0, 2.0001, 0.1)
cen = 0.5 * (edges[:-1] + edges[1:])
counts = np.zeros((centers.size, cen.size))
for k, c in enumerate(centers):
    xs = toy.metropolis_window(well, c, kappa, c, 150, 30, seed=100 + k, n_chains=4)[20:]
    idx = np.clip(np.searchsorted(edges, xs.ravel(), side="right") - 1, 0, cen.size - 1)
    counts[k] = np.bincount(idx, minlength=cen.size)
u = fe.harmonic_bias(centers, kappa, cen)
np.savetxt(out / "wham_counts.txt", counts, fmt="%d")
np.savetxt(out / "wham_u.txt", u, fmt="%.17g")
put("wham_centers", centers); put("wham_kappa", kappa); put("wham_edges_lo", edges[0]); put("wham_nbins", cen.size)
w = fe.wham(counts, u)
put("wham_p", w.p); put("wham_f", w.f)
put("wham_dg0", fe.delta_g(w.p, cen, 0.0))
sc = fe.delta_g_scan(w.p, cen, 0.0, offsets=(-0.2, 0.0, 0.2))
put("wham_scan", [sc["values"][k] for k in sorted(sc["values"], key=float)]); put("wham_scan_robust", sc["robust"])
m, occ = fe.mbar_from_histograms(counts, u)
put("mbar_f", m.f); O = m.overlap_matrix(); put("mbar_overlap_diag_neighbours", [O[k, k + 1] for k in range(centers.size - 1)])
pm = np.zeros(cen.size); pm[occ] = m.unbiased_weights(); put("mbar_dg0", fe.delta_g(pm, cen, 0.0))
w2 = fe.wham(counts, u, n_eff=counts.sum(axis=1) / 10.0)
put("wham_neff_p", w2.p)
put("profile_diff_halves", fe.profile_max_difference(w.p, w2.p, counts.sum(axis=0) > 20))

# ---- exchange log (9 windows, correct rule) and the same with a wrong rule
cs = np.arange(-1.6, 1.601, 0.4)
log, stats = toy.window_exchange(well, cs, 20.0, 800, 30, seed=3)
logw, _ = toy.window_exchange(well, cs, 20.0, 800, 30, seed=3, swap_rule="sign_flip")
for nm, lg in (("exchange_good.log", log), ("exchange_wrong.log", logw)):
    with open(out / nm, "w") as f:
        f.write("# parity_start = 0\n")
        for b_ in range(lg.n_blocks):
            f.write("%d %s %s\n" % (b_, " ".join("%.17g" % v for v in lg.x[b_]), " ".join("%d" % v for v in lg.assign[b_])))
put("exch_centers", cs); put("exch_kappa", 20.0)
sa = ex.swap_acceptance(log, 100)
put("exch_acc", sa["per_pair"]); put("exch_acc_median", sa["median"]); put("exch_acc_min", sa["min"])
rt = ex.round_trips_coordinate(log, -0.9, 0.9, burn=100)
put("exch_trips", rt["per_replica"]); put("exch_visit_both", rt["replicas_visiting_both"]); put("exch_max_coord", rt["max_coordinate"])
rl = ex.round_trips_label(log, 100)
put("exch_label_trips_total", rl["total"]); put("exch_label_trav_total", rl["traversals_total"])
uf = toy.harmonic_u(cs, 20.0)
for nm, lg in (("good", log), ("wrong", logw)):
    r_ = ex.swap_rule_check(lg, uf, burn=100)
    put("rule_%s_z" % nm, r_["z"]); put("rule_%s_obs" % nm, r_["observed"]); put("rule_%s_pred" % nm, r_["predicted"]); put("rule_%s_ok" % nm, r_["rule_ok"])
    put("rule_%s_binz" % nm, r_["worst_bin_abs_z"])

# ---- Markov chain: reversible, cycle, lumped
T, pi = toy.random_reversible_chain(5, 2)
d1 = toy.simulate_chain(T, 8000, 5)
np.savetxt(out / "dtraj_reversible.txt", d1, fmt="%d")
C = markov.count_matrix(d1, 1, 5)
db = markov.detailed_balance_residual(C)
put("db_chi2", db["chi2"]); put("db_dof", db["dof"]); put("db_p", db["pvalue"]); put("db_rel", db["relative_residual"])
ck = markov.chapman_kolmogorov(d1, 1, 5)
put("ck_z", ck["max_abs_z"]); put("ck_passed", ck["passed"])
for k in (2, 3, 4):
    put("ck_z_k%d" % k, ck["per_k"][k]["max_abs_z"])
Tc = np.array([[0.5, 0.4, 0.0, 0.1], [0.1, 0.5, 0.4, 0.0], [0.0, 0.1, 0.5, 0.4], [0.4, 0.0, 0.1, 0.5]])
dc = toy.simulate_chain(Tc, 20000, 3)
np.savetxt(out / "dtraj_cycle.txt", dc, fmt="%d")
dbc = markov.detailed_balance_residual(markov.count_matrix(dc, 1, 4))
put("dbcycle_chi2", dbc["chi2"]); put("dbcycle_rel", dbc["relative_residual"]); put("dbcycle_violated", dbc["violated"])
obs, _ = toy.lumped_non_markov_chain(100000, 2)
np.savetxt(out / "dtraj_lumped.txt", obs, fmt="%d")
ckl = markov.chapman_kolmogorov(obs, 1, 2)
put("cklumped_z", ckl["max_abs_z"]); put("cklumped_passed", ckl["passed"])

# ---- committor
rng = np.random.default_rng(0)
good = rng.binomial(100, np.clip(rng.normal(0.5, 0.1, 300), 0, 1))
bad = rng.binomial(100, rng.choice([0.05, 0.95], 300))
flat = rng.binomial(100, rng.random(500))
save_cols("shots_good.txt", good, np.full(300, 100))
save_cols("shots_bad.txt", bad, np.full(300, 100))
save_cols("shots_flat.txt", flat, np.full(500, 100))
for nm, kk in (("good", good), ("bad", bad)):
    r_ = committor.ts_slice_test(kk, 100)
    put("ts_%s_mean" % nm, r_["mean"]); put("ts_%s_var" % nm, r_["true_variance"]); put("ts_%s_adequate" % nm, r_["adequate"]); put("ts_%s_extreme" % nm, r_["fraction_extreme"])
fl = committor.flatness_test(flat, 100)
put("flat_chi2", fl["chi2"]); put("flat_p", fl["pvalue"]); put("flat_adequate", fl["adequate"])
q1, q2, q3 = rng.normal(size=(3, 400))
kk = rng.binomial(50, 0.5 * (1 + np.tanh(1.5 * q1)))
save_cols("bic_candidates.txt", q1, q2, q3, kk, np.full(400, 50))
scr = committor.bic_screening(np.c_[q1, q2, q3], kk, 50, names=["q1", "q2", "q3"])
put("bic_delta_vs_null", scr["delta_bic_vs_null"]); put("bic_best_bic", scr["best"]["bic"]); put("bic_informative", scr["informative"])
ref["bic_best_subset"] = ",".join(scr["best"]["subset"])

with open(out / "reference.txt", "w") as f:
    f.write("# Python reference results (utils/enh_diag) for the C++ tests; generated by make_reference.py\n")
    for k, v in ref.items():
        f.write("%s = %s\n" % (k, v))
print("wrote", len(ref), "reference values;", sum(p.stat().st_size for p in out.iterdir()) // 1024, "KiB in", out)
