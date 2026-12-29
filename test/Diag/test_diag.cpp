/*
 * test_diag.cpp - unit tests of the oxDNA_diag library.
 *
 * Three kinds of test, all without any external framework:
 *   1. AGREEMENT  the C++ results equal the Python reference (utils/enh_diag) on the same data files, with the tolerance
 *                 stated at each check (deterministic quantities to 1e-6 or better);
 *   2. CONTROLS   every negative control of the Python test suite still fires in the C++ code (stuck chains, wrong swap
 *                 rules, block-filter sampler, non-Markov chain, driven cycle, bimodal committor, broken gate inputs);
 *   3. FIXTURES   the toy systems behave as documented (exact density, mean first-passage time, determinism by seed) and the
 *                 multi-threaded paths give the same numbers as the serial ones.
 * Usage: test_diag reference_dir      (the directory test/Diag/reference of the repository)
 */
#include "../../src/Diag/assess.h"
#include "../../src/Diag/io.h"
#include "../../src/Diag/toy.h"

#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <random>

using namespace oxdiag;

static int g_checks = 0, g_failed = 0;
static const char *g_section = "";

#define CHECK(cond) do { g_checks++; if(!(cond)) { g_failed++; std::printf("FAIL [%s] %s:%d  %s\n", g_section, __FILE__, __LINE__, #cond); } } while(0)
#define CHECK_NEAR(a, b, rel, abs_) check_near(#a, (a), (b), (rel), (abs_), __LINE__)

static void check_near(const char *what, double a, double b, double rel, double abs_, int line) {
	g_checks++;
	const bool both_nan = std::isnan(a) && std::isnan(b);
	if(both_nan) {
		return;
	}
	const double tol = abs_ + rel * std::fabs(b);
	if(!(std::fabs(a - b) <= tol)) {
		g_failed++;
		std::printf("FAIL [%s] line %d  %s = %.12g, expected %.12g (tol %.3g)\n", g_section, line, what, a, b, tol);
	}
}

static void check_vec(const char *what, const Vec &a, const Vec &b, double rel, double abs_, int line) {
	g_checks++;
	if(a.size() != b.size()) {
		g_failed++;
		std::printf("FAIL [%s] line %d  %s has %d entries, expected %d\n", g_section, line, what, (int) a.size(), (int) b.size());
		return;
	}
	for(size_t i = 0; i < a.size(); i++) {
		if(!(std::fabs(a[i] - b[i]) <= abs_ + rel * std::fabs(b[i])) && !(std::isnan(a[i]) && std::isnan(b[i]))) {
			g_failed++;
			std::printf("FAIL [%s] line %d  %s[%d] = %.12g, expected %.12g\n", g_section, line, what, (int) i, a[i], b[i]);
			return;
		}
	}
}
#define CHECK_VEC(a, b, rel, abs_) check_vec(#a, (a), (b), (rel), (abs_), __LINE__)

static std::string REF;
static DiagInput ref;

static Matrix read_matrix(const std::string &file) {
	const std::vector<Vec> cols = read_columns(REF + "/" + file);
	Matrix m(cols[0].size(), cols.size());
	for(size_t j = 0; j < cols.size(); j++) {
		for(size_t i = 0; i < cols[j].size(); i++) {
			m(i, j) = cols[j][i];
		}
	}
	return m;
}

// ---------------------------------------------------------------- 1. agreement with the Python reference
static void test_timeseries_agreement() {
	g_section = "timeseries vs python";
	const Vec x = read_series(REF + "/series_transient.txt", 1);
	const TauResult t = tau_int(x);
	CHECK_NEAR(t.tau, ref.get_double("tau", 0.), 1e-9, 0.);
	CHECK((double) t.window == ref.get_double("tau_window", -1.));
	CHECK(t.window_found == (ref.get_double("tau_found", 0.) > 0.5));
	CHECK(t.reliable == (ref.get_double("tau_reliable", 0.) > 0.5));
	CHECK_NEAR(t.ess(), ref.get_double("ess", 0.), 1e-9, 0.);
	const EquilResult e = detect_equilibration(x);
	CHECK((double) e.t0 == ref.get_double("chodera_t0", -1.));
	CHECK_NEAR(e.g, ref.get_double("chodera_g", 0.), 1e-9, 0.);
	CHECK_NEAR(e.neff, ref.get_double("chodera_neff", 0.), 1e-9, 0.);
	CHECK(e.at_limit == (ref.get_double("chodera_at_limit", 0.) > 0.5));
	const Vec y(x.begin() + e.t0, x.end());
	const BlockResult b = block_average(y);
	CHECK_VEC(b.sem, ref.get_doubles("block_sem"), 1e-9, 0.);
	CHECK(b.plateau == (ref.get_double("block_plateau", 0.) > 0.5));
	CHECK_NEAR(b.spread, ref.get_double("block_spread", 0.), 1e-9, 1e-12);
	CHECK_NEAR(b.tolerance, ref.get_double("block_tol", 0.), 1e-9, 1e-12);
	const DriftResult d = drift_test(y);
	CHECK_NEAR(d.drift_z, ref.get_double("drift_z", 0.), 1e-9, 1e-12);
	CHECK_NEAR(d.mean_first, ref.get_double("drift_mean_first", 0.), 1e-9, 1e-12);
	CHECK_NEAR(d.sem_second, ref.get_double("drift_sem_second", 0.), 1e-9, 1e-12);
	CHECK_NEAR(sem_ess(y), ref.get_double("sem_ess", 0.), 1e-9, 0.);

	std::vector<Vec> chains;
	for(int i = 0; i < 4; i++) {
		chains.push_back(read_series(REF + "/chain" + std::to_string(i) + ".txt", 0));
	}
	const RhatResult r = split_rhat(chains);
	CHECK_NEAR(r.rhat, ref.get_double("rhat", 0.), 1e-9, 0.);
	CHECK_NEAR(r.classic, ref.get_double("rhat_classic", 0.), 1e-9, 0.);
	CHECK_NEAR(r.bulk, ref.get_double("rhat_bulk", 0.), 1e-9, 0.);
	CHECK_NEAR(r.folded, ref.get_double("rhat_folded", 0.), 1e-9, 0.);
	const TwoSidedResult tw = two_sided_test(std::vector<Vec>(chains.begin(), chains.begin() + 2), std::vector<Vec>(chains.begin() + 2, chains.end()));
	CHECK_NEAR(tw.mean_a, ref.get_double("twosided_mean_a", 0.), 1e-9, 1e-12);
	CHECK_NEAR(tw.sem_b, ref.get_double("twosided_sem_b", 0.), 1e-9, 1e-12);
	CHECK_NEAR(tw.z, ref.get_double("twosided_z", 0.), 1e-9, 1e-12);
	CHECK_NEAR(tw.ks, ref.get_double("twosided_ks", 0.), 1e-12, 1e-12);
	CHECK_NEAR(tw.ks_noise95, ref.get_double("twosided_ks_noise95", 0.), 1e-9, 0.);
	CHECK_NEAR(tw.jsd, ref.get_double("twosided_jsd", 0.), 1e-9, 1e-12);
	CHECK_NEAR(tw.rhat, ref.get_double("twosided_rhat", 0.), 1e-9, 0.);
	CHECK_NEAR(tw.ess_a, ref.get_double("twosided_ess_a", 0.), 1e-9, 0.);
	CHECK(tw.agree == (ref.get_double("twosided_agree", 0.) > 0.5));
	CHECK_NEAR(ks_distance(chains[0], chains[3]), ref.get_double("ks_chain0_chain3", 0.), 1e-12, 1e-12);
	CHECK_NEAR(jsd(chains[0], chains[3]), ref.get_double("jsd_chain0_chain3", 0.), 1e-9, 1e-12);
}

static void test_freeenergy_agreement() {
	g_section = "free energy vs python";
	const Matrix counts = read_matrix("wham_counts.txt"), u = read_matrix("wham_u.txt");
	const WhamResult w = wham(counts, u);
	CHECK(w.info.converged && w.info.connected);
	CHECK_VEC(w.p, ref.get_doubles("wham_p"), 1e-7, 1e-12);
	CHECK_VEC(w.f, ref.get_doubles("wham_f"), 1e-7, 1e-7);
	const size_t B = counts.cols;
	Vec cen(B);
	const double lo = ref.get_double("wham_edges_lo", 0.);
	for(size_t b = 0; b < B; b++) {
		cen[b] = lo + 0.1 * ((double) b + 0.5);
	}
	double dg;
	CHECK(delta_g(w.p, cen, 0., dg));
	CHECK_NEAR(dg, ref.get_double("wham_dg0", 0.), 1e-7, 1e-7);
	const DeltaGScan sc = delta_g_scan(w.p, cen, 0., Vec({-0.2, 0., 0.2}));
	CHECK_VEC(sc.values, ref.get_doubles("wham_scan"), 1e-6, 1e-6);
	CHECK(sc.robust == (ref.get_double("wham_scan_robust", 0.) > 0.5));
	std::vector<size_t> occ;
	const MbarResult m = mbar_from_histograms(counts, u, occ);
	CHECK(m.info.converged);
	CHECK_VEC(m.f, ref.get_doubles("mbar_f"), 1e-6, 1e-6);
	const Matrix O = m.overlap_matrix();
	Vec nb;
	for(size_t k = 0; k + 1 < O.rows; k++) {
		nb.push_back(O(k, k + 1));
		double rowsum = 0.;
		for(size_t l = 0; l < O.cols; l++) {
			rowsum += O(k, l);
		}
		CHECK_NEAR(rowsum, 1., 0., 1e-8);
	}
	CHECK_VEC(nb, ref.get_doubles("mbar_overlap_diag_neighbours"), 1e-6, 1e-9);
	Vec pm(B, 0.);
	const Vec uw = m.unbiased_weights();
	for(size_t j = 0; j < occ.size(); j++) {
		pm[occ[j]] = uw[j];
	}
	CHECK(delta_g(pm, cen, 0., dg));
	CHECK_NEAR(dg, ref.get_double("mbar_dg0", 0.), 1e-7, 1e-7);
	Vec neff(counts.rows);
	for(size_t k = 0; k < counts.rows; k++) {
		double s = 0.;
		for(size_t b = 0; b < B; b++) {
			s += counts(k, b);
		}
		neff[k] = s / 10.;
	}
	const WhamResult w2 = wham(counts, u, &neff);
	CHECK_VEC(w2.p, ref.get_doubles("wham_neff_p"), 1e-6, 1e-12);
	std::vector<bool> mask(B);
	for(size_t b = 0; b < B; b++) {
		double s = 0.;
		for(size_t k = 0; k < counts.rows; k++) {
			s += counts(k, b);
		}
		mask[b] = s > 20.;
	}
	CHECK_NEAR(profile_max_difference(w.p, w2.p, mask), ref.get_double("profile_diff_halves", 0.), 1e-6, 1e-9);
}

static void test_exchange_agreement() {
	g_section = "exchange vs python";
	const ExchangeLog good = read_exchange_log(REF + "/exchange_good.log"), wrong = read_exchange_log(REF + "/exchange_wrong.log");
	const SwapAcceptance sa = swap_acceptance(good, 100);
	CHECK_VEC(sa.per_pair, ref.get_doubles("exch_acc"), 1e-12, 1e-12);
	CHECK_NEAR(sa.median, ref.get_double("exch_acc_median", 0.), 1e-12, 1e-12);
	CHECK_NEAR(sa.min, ref.get_double("exch_acc_min", 0.), 1e-12, 1e-12);
	const RoundTrips rt = round_trips_coordinate(good, -0.9, 0.9, 100);
	Vec trips(rt.per_replica.begin(), rt.per_replica.end());
	CHECK_VEC(trips, ref.get_doubles("exch_trips"), 0., 0.);
	CHECK(rt.replicas_visiting_both == (int) ref.get_double("exch_visit_both", -1.));
	CHECK_NEAR(rt.max_coordinate, ref.get_double("exch_max_coord", 0.), 1e-12, 1e-12);
	const RoundTrips rl = round_trips_label(good, 100);
	CHECK(rl.total == (int) ref.get_double("exch_label_trips_total", -1.));
	CHECK(rl.traversals_total == (int) ref.get_double("exch_label_trav_total", -1.));
	const BiasFunction ub = harmonic_bias_function(ref.get_doubles("exch_centers"), Vec(1, ref.get_double("exch_kappa", 0.)));
	const SwapRuleCheck g = swap_rule_check(good, ub, 100), w = swap_rule_check(wrong, ub, 100);
	CHECK_NEAR(g.z, ref.get_double("rule_good_z", 0.), 1e-7, 1e-9);
	CHECK_NEAR(g.observed, ref.get_double("rule_good_obs", 0.), 1e-9, 0.);
	CHECK_NEAR(g.predicted, ref.get_double("rule_good_pred", 0.), 1e-9, 0.);
	CHECK_NEAR(g.worst_bin_abs_z, ref.get_double("rule_good_binz", 0.), 1e-7, 1e-9);
	CHECK_NEAR(w.z, ref.get_double("rule_wrong_z", 0.), 1e-7, 1e-9);
	CHECK(g.rule_ok == (ref.get_double("rule_good_ok", 0.) > 0.5));
	// negative control: the sign-flipped rule is flagged in the C++ code too
	CHECK(g.rule_ok && !w.rule_ok && std::fabs(w.z) > 10.);
}

static void test_markov_agreement() {
	g_section = "markov vs python";
	const std::vector<DTraj> d1(1, read_dtraj(REF + "/dtraj_reversible.txt")), dc(1, read_dtraj(REF + "/dtraj_cycle.txt")), dl(1, read_dtraj(REF + "/dtraj_lumped.txt"));
	const DetailedBalance db = detailed_balance_residual(count_matrix(d1, 1, 5));
	CHECK_NEAR(db.chi2, ref.get_double("db_chi2", 0.), 1e-9, 1e-12);
	CHECK(db.dof == (int) ref.get_double("db_dof", -1.));
	CHECK_NEAR(db.pvalue, ref.get_double("db_p", 0.), 1e-7, 1e-12);
	CHECK_NEAR(db.relative_residual, ref.get_double("db_rel", 0.), 1e-9, 1e-12);
	const ChapmanKolmogorov ck = chapman_kolmogorov(d1, 1, 5);
	CHECK_NEAR(ck.max_abs_z, ref.get_double("ck_z", 0.), 1e-7, 1e-9);
	CHECK_NEAR(ck.max_abs_z_per_k[1], ref.get_double("ck_z_k3", 0.), 1e-7, 1e-9);
	CHECK(ck.passed == (ref.get_double("ck_passed", 0.) > 0.5));
	const DetailedBalance dbc = detailed_balance_residual(count_matrix(dc, 1, 4));
	CHECK_NEAR(dbc.chi2, ref.get_double("dbcycle_chi2", 0.), 1e-9, 1e-9);
	CHECK(dbc.violated && (ref.get_double("dbcycle_violated", 0.) > 0.5)); // negative control: a driven cycle is flagged
	const ChapmanKolmogorov cl = chapman_kolmogorov(dl, 1, 2);
	CHECK_NEAR(cl.max_abs_z, ref.get_double("cklumped_z", 0.), 1e-7, 1e-9);
	CHECK(!cl.passed); // negative control: the lumped chain is not Markov
}

static void test_committor_agreement() {
	g_section = "committor vs python";
	Vec kg, ng, kb, nb, kf, nf;
	read_shots(REF + "/shots_good.txt", kg, ng);
	read_shots(REF + "/shots_bad.txt", kb, nb);
	read_shots(REF + "/shots_flat.txt", kf, nf);
	const CommittorTest g = committor_ts_slice_test(kg, ng), b = committor_ts_slice_test(kb, nb), f = committor_flatness_test(kf, nf);
	CHECK_NEAR(g.mean, ref.get_double("ts_good_mean", 0.), 1e-12, 1e-12);
	CHECK_NEAR(g.true_variance, ref.get_double("ts_good_var", 0.), 1e-9, 1e-12);
	CHECK(g.adequate && !b.adequate); // negative control: the two-basin committor is rejected
	CHECK_NEAR(b.fraction_extreme, ref.get_double("ts_bad_extreme", 0.), 1e-12, 1e-12);
	CHECK_NEAR(f.chi2, ref.get_double("flat_chi2", 0.), 1e-9, 1e-12);
	CHECK_NEAR(f.pvalue, ref.get_double("flat_p", 0.), 1e-7, 1e-12);
	const std::vector<Vec> cols = read_columns(REF + "/bic_candidates.txt");
	Matrix cand(cols[0].size(), 3);
	for(size_t i = 0; i < cand.rows; i++) {
		for(size_t j = 0; j < 3; j++) {
			cand(i, j) = cols[j][i];
		}
	}
	const BicScreening s = bic_screening(cand, cols[3], Vec(1, 50.), {"q1", "q2", "q3"});
	CHECK_NEAR(s.delta_bic_vs_null, ref.get_double("bic_delta_vs_null", 0.), 1e-5, 1e-4);
	CHECK_NEAR(s.best.bic, ref.get_double("bic_best_bic", 0.), 1e-6, 1e-3);
	CHECK(s.informative && s.best.subset.size() == 1 && s.best.subset[0] == ref.get_string("bic_best_subset", ""));
	CHECK(coordinate_adequate({"q1"}, s) && !coordinate_adequate({"q2"}, s)); // the decoy is rejected
}

// ---------------------------------------------------------------- 2. negative controls and gates
static GateResults ideal_results() {
	GateResults r;
	r.has_e1 = true;
	r.e1_n_starts = {{"folded", 2}, {"unfolded", 2}};
	r.e1_seeds_recorded = true;
	r.e1_windows.assign(10, std::make_pair(0.5, 0.08));
	r.has_e2 = true;
	r.e2_burn_in_method = "chodera";
	r.e2_windows.assign(10, std::make_pair(0.4, true));
	r.has_e3 = true;
	r.e3_windows.assign(10, std::make_pair(300., 300.));
	r.e3_bin_counts.assign(12, 120.);
	r.has_e4 = true;
	r.e4_plateau.assign(10, true);
	r.e4_dg_ci_width = {0.8};
	r.has_e5 = true;
	r.e5_half_dF_max = 0.6;
	r.e5_has_seed = true;
	r.e5_seed_dF_max = 0.8;
	r.e5_wham_mbar = 0.01;
	r.e5_overlap_min = 0.12;
	r.has_e6 = true;
	r.e6_range = 0.4;
	r.e6_all_defined = true;
	r.e6_q_fold_from_structure = true;
	r.has_committor = r.committor_adequate = r.committor_shots_ok = true;
	r.has_e8 = true;
	r.e8_swap_median = 0.35;
	r.e8_swap_min = 0.2;
	r.e8_trips_min = 4;
	r.e8_trips_median = 7;
	r.e8_rule_known = r.e8_rule_ok = true;
	r.has_e9 = r.e9_known_answer = r.e9_wrong_rule_detected = true;
	return r;
}

static void expect_only_gate_fails(const char *name, const GateResults &r, int gate) {
	const Verdict v = evaluate_gates(r);
	g_checks++;
	if(v.gate[gate].status != 0 || v.failed.size() != 1 || v.all_pass) {
		g_failed++;
		std::printf("FAIL [gates] corruption '%s' should fail exactly E%d, got failed=%d\n", name, gate + 1, (int) v.failed.size());
	}
}

static void test_gates() {
	g_section = "gates";
	CHECK(evaluate_gates(ideal_results()).all_pass);
	GateResults r;
	r = ideal_results(); r.e1_n_starts = {{"folded", 2}, {"unfolded", 1}}; expect_only_gate_fails("one start", r, 0);
	r = ideal_results(); r.e1_seeds_recorded = false; expect_only_gate_fails("seeds", r, 0);
	r = ideal_results(); r.e1_windows.assign(10, std::make_pair(5.0, 0.1)); expect_only_gate_fails("z", r, 0);
	r = ideal_results(); r.e1_windows.assign(10, std::make_pair(0.5, 0.5)); expect_only_gate_fails("ks", r, 0);
	r = ideal_results(); r.e2_burn_in_method = "fixed_10_percent"; expect_only_gate_fails("burn-in method", r, 1);
	r = ideal_results(); r.e2_windows[9] = std::make_pair(2.5, true); expect_only_gate_fails("drift", r, 1);
	r = ideal_results(); r.e2_windows.assign(10, std::make_pair(0.4, false)); expect_only_gate_fails("not equilibrated", r, 1);
	r = ideal_results(); r.e3_windows[9] = std::make_pair(7., 7.); expect_only_gate_fails("ess", r, 2);
	r = ideal_results(); r.e3_bin_counts[0] = 3.; expect_only_gate_fails("bin count", r, 2);
	r = ideal_results(); r.e4_plateau[9] = false; expect_only_gate_fails("plateau", r, 3);
	r = ideal_results(); r.e4_dg_ci_width = {3.1}; expect_only_gate_fails("ci width", r, 3);
	r = ideal_results(); r.e4_dg_ci_width = {NAN}; expect_only_gate_fails("ci undefined", r, 3);
	r = ideal_results(); r.e5_half_dF_max = 3.; expect_only_gate_fails("half dF", r, 4);
	r = ideal_results(); r.e5_seed_dF_max = NAN; expect_only_gate_fails("seed dF undefined", r, 4);
	r = ideal_results(); r.e5_wham_mbar = 0.9; expect_only_gate_fails("wham-mbar", r, 4);
	r = ideal_results(); r.e5_wham_mbar = NAN; expect_only_gate_fails("wham-mbar undefined", r, 4);
	r = ideal_results(); r.e5_overlap_min = 0.01; expect_only_gate_fails("overlap", r, 4);
	r = ideal_results(); r.e6_q_fold_from_structure = false; expect_only_gate_fails("q_fold attestation", r, 5);
	r = ideal_results(); r.e6_range = 3.; expect_only_gate_fails("scan range", r, 5);
	r = ideal_results(); r.e6_all_defined = false; expect_only_gate_fails("scan undefined", r, 5);
	r = ideal_results(); r.committor_adequate = false; expect_only_gate_fails("committor", r, 6);
	r = ideal_results(); r.committor_shots_ok = false; expect_only_gate_fails("committor shots", r, 6);
	r = ideal_results(); r.e8_swap_median = 0.12; expect_only_gate_fails("swap median", r, 7);
	r = ideal_results(); r.e8_swap_min = 0.01; expect_only_gate_fails("swap min", r, 7);
	r = ideal_results(); r.e8_trips_min = 0; expect_only_gate_fails("round trips", r, 7);
	r = ideal_results(); r.e8_rule_ok = false; expect_only_gate_fails("swap rule", r, 7);
	r = ideal_results(); r.e9_known_answer = false; expect_only_gate_fails("known answer", r, 8);
	r = ideal_results(); r.e9_wrong_rule_detected = false; expect_only_gate_fails("wrong rule undetected", r, 8);
	// missing input: not evaluated, and the overall verdict is not a pass
	r = ideal_results(); r.has_e9 = false; r.has_committor = false;
	const Verdict v = evaluate_gates(r);
	CHECK(v.gate[8].status == -1 && v.gate[6].status == -1 && !v.all_pass && v.failed.empty());
	// option: the R1 median rule and the calibrated proposal
	r = ideal_results(); r.e8_trips_min = 0;
	Thresholds t;
	t.e8_round_trips_rule = "median";
	CHECK(evaluate_gates(r, t).gate[7].status == 1);
	r = ideal_results(); r.e2_windows[0] = std::make_pair(2., true);
	CHECK(evaluate_gates(r).gate[1].status == 0 && evaluate_gates(r, calibrated_thresholds()).gate[1].status == 1);
}

static void test_timeseries_controls() {
	g_section = "timeseries controls";
	const double phi = 0.9;
	Vec est;
	for(int s = 0; s < 6; s++) {
		est.push_back(tau_int(ar1_series(100000, phi, 10 + s)).tau);
	}
	CHECK_NEAR(mean(est), (1 + phi) / (1 - phi), 0.06, 0.); // recovers the known autocorrelation time
	const TauResult c = tau_int(Vec(1000, 3.));
	CHECK(c.constant && c.ess() == 1. && !c.reliable);
	CHECK(!tau_int(ar1_series(300, 0.95, 2)).reliable);
	Vec rw(5000);
	double acc = 0.;
	std::mt19937_64 g(1);
	std::normal_distribution<double> nd(0., 1.);
	for(size_t i = 0; i < rw.size(); i++) {
		acc += nd(g);
		rw[i] = acc;
	}
	CHECK(!tau_int(rw).reliable && tau_int(rw).ess() < 25.);
	CHECK(!block_average(rw).plateau);
	CHECK(block_average(ar1_series(1 << 17, 0.9, 11)).plateau);
	CHECK(!block_average(Vec(4096, 2.)).plateau);
	// stuck chains in two basins: R-hat, z and KS all flag them
	Vec left = ar1_series(5000, 0.9, 1), right = ar1_series(5000, 0.9, 2);
	for(size_t i = 0; i < left.size(); i++) {
		left[i] = -1. + 0.1 * left[i];
		right[i] = 1. + 0.1 * right[i];
	}
	const TwoSidedResult t2 = two_sided_test(std::vector<Vec>(2, left), std::vector<Vec>(2, right));
	CHECK(!t2.agree && t2.z > 2. && t2.ks > 0.2 && !t2.rhat_ok);
	const RhatResult rs = split_rhat(std::vector<Vec>{Vec(100, 0.), Vec(100, 1.)});
	CHECK(std::isinf(rs.classic));
	// identical distributions agree; a planted burn-in is found
	const TwoSidedResult t3 = two_sided_test({ar1_series(8000, 0.8, 100), ar1_series(8000, 0.8, 101)}, {ar1_series(8000, 0.8, 200), ar1_series(8000, 0.8, 201)});
	CHECK(t3.agree && t3.rhat < 1.1);
	Vec y = ar1_series(20000, 0.9, 4);
	for(size_t i = 0; i < y.size(); i++) {
		y[i] += 12. * std::exp(-(double) i / 400.);
	}
	const EquilResult e = detect_equilibration(y);
	CHECK(e.t0 >= 300 && e.t0 <= 4000 && !e.at_limit);
	Vec slow(8000);
	std::mt19937_64 g2(1);
	for(size_t i = 0; i < slow.size(); i++) {
		slow[i] = nd(g2) + 10. * std::exp(-(double) i / 3000.);
	}
	CHECK(detect_equilibration(slow).at_limit);
	// drift test sees a drift and a step
	Vec drift = ar1_series(20000, 0.8, 3);
	for(size_t i = 0; i < drift.size(); i++) {
		drift[i] += 3. * (double) i / 20000.;
	}
	CHECK(drift_test(drift).drift_z > 3.);
	CHECK_NEAR(ks_distance(Vec{1, 2, 3}, Vec{1, 2, 3}), 0., 0., 0.);
	CHECK_NEAR(ks_distance(Vec{1, 2, 3}, Vec{10, 20, 30}), 1., 0., 1e-12);
	CHECK_NEAR(jsd(Vec{1, 2, 3, 4}, Vec{101, 102, 103, 104}), 1., 0., 1e-9);
}

static void test_exchange_controls() {
	g_section = "exchange controls";
	const DoubleWell well;
	Vec centers;
	for(double c = -1.6; c < 1.601; c += 0.2) {
		centers.push_back(c);
	}
	const BiasFunction ub = harmonic_bias_function(centers, Vec(1, 20.));
	const ExchangeLog good = window_exchange(well, centers, 20., 2000, 30, 3);
	CHECK(swap_rule_check(good, ub, 200).rule_ok);
	const RoundTrips rt = round_trips_coordinate(good, -0.9, 0.9, 200);
	CHECK(rt.min >= 2 && rt.replicas_visiting_both == (int) centers.size());
	SwapRule rules[3] = {SwapRule::ALWAYS, SwapRule::SIGN_FLIP, SwapRule::HALF};
	for(int i = 0; i < 3; i++) {
		const ExchangeLog bad = window_exchange(well, centers, 20., 2000, 30, 3, Kernel::PER_MOVE, rules[i]);
		const SwapRuleCheck c = swap_rule_check(bad, ub, 200);
		CHECK(!c.rule_ok && std::fabs(c.z) > 10.);
	}
	// block filter on the unbiased kernel: cannot cross, while the per-move bias crosses within a block or two
	const DoubleWell high{8., 1., 1.};
	const Matrix pm = metropolis_window(high, 0., 20., -1., 150, 100, 1, 0.25, 8);
	double acc = 0.;
	const Matrix bf = block_filter_window(high, 0., 20., -1., 150, 100, 1, 0.25, 8, &acc);
	size_t npm = 0, nbf = 0;
	for(size_t i = 0; i < pm.data.size(); i++) {
		npm += pm.data[i] > 0.;
		nbf += bf.data[i] > 0.;
	}
	CHECK((double) npm / pm.data.size() > 0.3 && (double) nbf / bf.data.size() < 0.02 && acc > 0.02 && acc < 0.5);
	// the block-filter exchange has label-space trips but (almost) no coordinate-space trips
	const DoubleWell v10{10., 1., 1.};
	Vec c2;
	for(double c = -1.6; c < 1.601; c += 0.4) {
		c2.push_back(c);
	}
	const ExchangeLog filt = window_exchange(v10, c2, 12., 1500, 100, 2, Kernel::BLOCK_FILTER, SwapRule::ALWAYS);
	const RoundTrips lab = round_trips_label(filt, 100), crd = round_trips_coordinate(filt, -0.9, 0.9, 100);
	CHECK(lab.total > 200 && crd.total <= 6 && crd.total * 50 < lab.total && crd.replicas_visiting_both <= 8);
	// burn-in awareness
	const Vec s{0, 10, 0, 10, 0, 5, 10, 0};
	CHECK(count_round_trips(s, 1, 9) == 3 && count_round_trips(s, 1, 9, 3) == 1 && count_round_trips(s, 1, 9, 5) == 0);
	CHECK(count_traversals(Vec{0, 10, 0, 10}, 1, 9) == 3);
}

// ---------------------------------------------------------------- 3. fixtures and threads
static void test_fixtures() {
	g_section = "toy fixtures";
	const DoubleWell w;
	Vec edges;
	for(double e = -2.5; e < 2.5001; e += 0.1) {
		edges.push_back(e);
	}
	const Vec p = w.p_bins(edges);
	double s = 0.;
	for(size_t i = 0; i < p.size(); i++) {
		s += p[i];
		CHECK_NEAR(p[i], p[p.size() - 1 - i], 0., 1e-8);
	}
	CHECK_NEAR(s, 1., 0., 1e-4);
	const DoubleWell h{8., 1., 1.};
	CHECK_NEAR(h.kramers_rate() * h.mfpt(-1., 0.9), 1., 0., 0.15);
	CHECK_NEAR(w.committor_ab(0., -0.9, 0.9), 0.5, 0., 1e-9);
	const Matrix a = metropolis_window(w, 0., 5., -1., 20, 10, 3), b = metropolis_window(w, 0., 5., -1., 20, 10, 3), c = metropolis_window(w, 0., 5., -1., 20, 10, 4);
	CHECK(a.data == b.data && a.data != c.data); // deterministic by seed
	Matrix T;
	Vec pi;
	birth_death_chain(5, 0.3, Vec({0, 0.5, 1, 0.5, 0}), T, pi);
	const DTraj d = simulate_chain(T, 200000, 1);
	Vec freq(5, 0.);
	for(size_t i = 0; i < d.size(); i++) {
		freq[(size_t) d[i]] += 1. / (double) d.size();
	}
	CHECK_VEC(freq, pi, 0., 0.02);
	CHECK_VEC(stationary_distribution(T), pi, 0., 1e-9);
	// WHAM of independent windows recovers the analytic profile
	Vec centers;
	for(double c0 = -1.6; c0 < 1.601; c0 += 0.2) {
		centers.push_back(c0);
	}
	Vec ed;
	for(double e = -2.0; e < 2.0001; e += 0.1) {
		ed.push_back(e);
	}
	const size_t B = ed.size() - 1;
	Vec cen(B);
	for(size_t i = 0; i < B; i++) {
		cen[i] = 0.5 * (ed[i] + ed[i + 1]);
	}
	Matrix counts(centers.size(), B);
	for(size_t k = 0; k < centers.size(); k++) {
		const Matrix x = metropolis_window(w, centers[k], 20., centers[k], 500, 30, 100 + k, 0.25, 8);
		for(size_t i = 50 * 8; i < x.data.size(); i++) {
			long bi = (long) std::floor((x.data[i] - ed[0]) / 0.1);
			bi = std::min<long>(std::max<long>(bi, 0), (long) B - 1);
			counts(k, (size_t) bi) += 1.;
		}
	}
	const WhamResult r = wham(counts, harmonic_bias(centers, Vec(1, 20.), cen));
	const Vec pt = w.p_bins(ed);
	double off = 0., n = 0.;
	for(size_t i = 0; i < B; i++) {
		if(pt[i] > 2e-3) {
			off += std::log(r.p[i] / pt[i]);
			n += 1.;
		}
	}
	off /= n;
	double maxerr = 0.;
	for(size_t i = 0; i < B; i++) {
		if(pt[i] > 2e-3) {
			maxerr = std::max(maxerr, std::fabs(std::log(r.p[i] / pt[i]) - off));
		}
	}
	CHECK(maxerr < 0.25);
	// negative control: wrong window centres give a wrong profile
	Vec wrong(centers.rbegin(), centers.rend());
	for(size_t i = 0; i < wrong.size(); i++) {
		wrong[i] *= 0.5;
	}
	const WhamResult rw = wham(counts, harmonic_bias(wrong, Vec(1, 20.), cen));
	off = 0.;
	for(size_t i = 0; i < B; i++) {
		if(pt[i] > 2e-3) {
			off += std::log(std::max(rw.p[i], 1e-12) / pt[i]) / n;
		}
	}
	maxerr = 0.;
	for(size_t i = 0; i < B; i++) {
		if(pt[i] > 2e-3) {
			maxerr = std::max(maxerr, std::fabs(std::log(std::max(rw.p[i], 1e-12) / pt[i]) - off));
		}
	}
	CHECK(maxerr > 0.8);
	// disconnected windows are flagged
	Matrix c2(2, 20), u2 = harmonic_bias(Vec({2., 17.}), Vec(1, 50.), Vec({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19}));
	c2(0, 1) = 30; c2(0, 2) = 40; c2(0, 3) = 30; c2(1, 16) = 30; c2(1, 17) = 40; c2(1, 18) = 30;
	CHECK(!wham(c2, u2).info.connected);
	// R1-like threshold dependence is flagged, an empty state is not robust
	Vec q(10), pp(10, 0.), pe(10, 0.);
	for(size_t i = 0; i < 10; i++) {
		q[i] = (double) i;
	}
	pp[3] = 0.01; pp[4] = 0.04; pp[5] = 0.2; pp[6] = 0.5; pp[7] = 0.25;
	pe[0] = 1.;
	CHECK(!delta_g_scan(pp, q, 5., Vec({-2., 0., 2.})).robust && delta_g_scan(pp, q, 5., Vec({-2., 0., 2.})).range > 2.);
	CHECK(!delta_g_scan(pe, q, 5., Vec({-2., 0., 2.})).robust);
}

static void test_threads() {
	g_section = "threads";
	// the bootstrap and the cell assessment do not depend on the number of threads
	const DoubleWell well;
	UmbrellaCell cell;
	for(double c = -1.5; c < 1.501; c += 0.25) {
		cell.centers.push_back(c);
	}
	cell.kappas = Vec(1, 30.);
	for(double e = -2.0; e < 2.0001; e += 0.1) {
		cell.edges.push_back(e);
	}
	cell.q_fold = 0.;
	cell.q_fold_from_structure = true;
	cell.lo = -0.9;
	cell.hi = 0.9;
	cell.dg_offsets = Vec({-0.2, 0., 0.2});
	for(int i = 0; i < 4; i++) {
		UmbrellaSet s;
		s.label = std::string(i < 2 ? "folded" : "unfolded") + std::to_string(i % 2 + 1);
		s.side = i < 2 ? "folded" : "unfolded";
		s.has_seed = true;
		s.seed = 20 + i;
		s.log = window_exchange(well, cell.centers, 30., 3000, 30, (unsigned long long) s.seed, Kernel::PER_MOVE, SwapRule::CORRECT, i < 2 ? 1. : -1.);
		cell.sets.push_back(s);
	}
	const CellAssessment a1 = assess_cell(cell, 60, 5, Thresholds(), 1), a4 = assess_cell(cell, 60, 5, Thresholds(), 4);
	for(size_t i = 0; i < a1.sets.size(); i++) {
		CHECK(a1.sets[i].burn == a4.sets[i].burn);
		CHECK_NEAR(a1.sets[i].delta_g, a4.sets[i].delta_g, 1e-12, 1e-12);
		CHECK_NEAR(a1.sets[i].bootstrap_at_q_fold.lo, a4.sets[i].bootstrap_at_q_fold.lo, 0., 1e-12);
		CHECK_NEAR(a1.sets[i].bootstrap_at_q_fold.hi, a4.sets[i].bootstrap_at_q_fold.hi, 0., 1e-12);
		CHECK_VEC(a1.sets[i].ess_per_window, a4.sets[i].ess_per_window, 0., 1e-12);
		CHECK(a1.sets[i].verdict.failed == a4.sets[i].verdict.failed);
		// a correct, stationary toy run passes the gates that do not suffer from multiplicity, with and without threads
		CHECK(a1.sets[i].verdict.gate[7].status == 1 && a1.sets[i].verdict.gate[5].status == 1);
	}
	CHECK_NEAR(a1.delta_g_spread, a4.delta_g_spread, 1e-12, 1e-12);
	// block-filter negative control through the whole chain: the two sides disagree, no coordinate trips
	UmbrellaCell bad = cell;
	for(size_t i = 0; i < bad.sets.size(); i++) {
		bad.sets[i].log = window_exchange(DoubleWell{10., 1., 1.}, bad.centers, 30., 800, 60, (unsigned long long) bad.sets[i].seed, Kernel::BLOCK_FILTER, SwapRule::CORRECT, i < 2 ? 1. : -1.);
	}
	const CellAssessment ab = assess_cell(bad, 30, 5, calibrated_thresholds(), 2);
	CHECK(!ab.converged);
	for(size_t i = 0; i < ab.sets.size(); i++) {
		CHECK(ab.sets[i].verdict.gate[0].status == 0 && ab.sets[i].verdict.gate[7].status == 0);
	}
}

int main(int argc, char *argv[]) {
	if(argc < 2) {
		std::printf("usage: test_diag reference_dir\n");
		return 2;
	}
	REF = argv[1];
	try {
		ref.read_file(REF + "/reference.txt");
		test_timeseries_agreement();
		test_freeenergy_agreement();
		test_exchange_agreement();
		test_markov_agreement();
		test_committor_agreement();
		test_gates();
		test_timeseries_controls();
		test_exchange_controls();
		test_fixtures();
		test_threads();
	}
	catch(const std::exception &e) {
		std::printf("test_diag: exception: %s\n", e.what());
		return 2;
	}
	std::printf("test_diag: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed ? 1 : 0;
}
