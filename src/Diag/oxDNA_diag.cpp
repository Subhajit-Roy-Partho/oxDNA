/*
 * oxDNA_diag - equilibrium-confirmation diagnostics for simulation output (standalone tool, no Python needed).
 *
 * Usage:  oxDNA_diag input_file [key=value ...]        (command-line key=value pairs override the input file)
 *         oxDNA_diag --help
 *
 * The input file uses the oxDNA syntax (key = value).  `task` selects the analysis:
 *   timeseries  autocorrelation time, ESS, block averaging, Chodera burn-in, drift, R-hat over several chains
 *   windows     independent umbrella windows given as observable files: WHAM, MBAR, overlap, delta-G, bootstrap
 *   umbrella    window-exchange logs from >= 2 starts per side: the full gate evaluation E1-E9
 *   histogram   oxDNA VMMC histogram file: unbiased profile and delta-G
 *   markov      discrete trajectories: count matrix, detailed-balance residual, Chapman-Kolmogorov test
 *   committor   shooting results: committor-histogram tests
 *   selftest    toy-system checks including the negative controls
 *   toy_exchange  write four window-exchange logs of the toy double well (two starts per side) plus a ready input file,
 *               for trying the tool and for benchmarks
 * Results are written as JSON (key `output`, default stdout); gate verdicts are also printed in plain text on stderr.
 * See docs/source/oxDNA_diag.md for all keys.  Algorithms and thresholds: utils/enh_diag/PROTOCOL_diag.md.
 */
#include "assess.h"
#include "io.h"
#include "toy.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace oxdiag;

namespace {

void write_verdict(JsonWriter &j, const Verdict &v) {
	j.begin_object("gates");
	for(int i = 0; i < 9; i++) {
		const GateVerdict &g = v.gate[i];
		j.begin_object(g.name);
		j.value("status", g.status == 1 ? "pass" : (g.status == 0 ? "fail" : "not_evaluated"));
		j.array("reasons", g.reasons);
		j.begin_object("numbers");
		for(size_t n = 0; n < g.numbers.size(); n++) {
			j.value(g.numbers[n].first, g.numbers[n].second);
		}
		j.end_object();
		j.end_object();
	}
	j.end_object();
	j.value("all_pass", v.all_pass);
	j.array("failed", v.failed);
	j.array("not_evaluated", v.not_evaluated);
}

// ---------------------------------------------------------------- task: timeseries
void task_timeseries(DiagInput &in, JsonWriter &j) {
	const std::vector<std::string> files = in.get_list("series_files", true);
	const size_t column = (size_t) in.get_int("column", 1);
	const size_t skip = (size_t) in.get_int("skip", 0);
	std::vector<Vec> chains;
	for(size_t i = 0; i < files.size(); i++) {
		chains.push_back(read_series(files[i], column, skip));
	}
	j.value("task", "timeseries");
	j.begin_array("chains");
	std::vector<Vec> post;
	for(size_t i = 0; i < chains.size(); i++) {
		const Vec &x = chains[i];
		const EquilResult eq = detect_equilibration(x);
		const Vec y(x.begin() + eq.t0, x.end());
		const TauResult tf = tau_int(x), tp = tau_int(y);
		const BlockResult bl = block_average(y);
		const DriftResult dr = drift_test(y);
		post.push_back(y);
		j.begin_object();
		j.value("file", files[i]);
		j.value("n", x.size());
		j.value("mean", mean(x));
		j.value("tau_int_full", tf.tau);
		j.value("ess_full", tf.ess());
		j.value("t0_chodera", eq.t0);
		j.value("equilibration_at_limit", eq.at_limit);
		j.value("n_after_burn", y.size());
		j.value("mean_after_burn", mean(y));
		j.value("tau_int", tp.tau);
		j.value("ess", tp.ess());
		j.value("tau_reliable", tp.reliable);
		j.value("constant", tp.constant);
		j.value("sem_ess", sem_ess(y));
		j.value("block_plateau", bl.plateau);
		j.value("block_sem_plateau", bl.sem_plateau);
		j.value("block_naive_sem", bl.naive_sem);
		j.value("half_drift_z", dr.drift_z);
		j.end_object();
	}
	j.end_array();
	if(post.size() >= 2) {
		const RhatResult r = split_rhat(post);
		j.begin_object("split_rhat");
		j.value("rhat", r.rhat);
		j.value("classic", r.classic);
		j.value("bulk", r.bulk);
		j.value("folded", r.folded);
		j.end_object();
	}
}

// ---------------------------------------------------------------- shared: bias and bins of an umbrella system
void read_bias(DiagInput &in, size_t n_windows, Vec &centers, Vec &kappas) {
	if(in.has("bias_centers")) {
		centers = in.get_doubles("bias_centers");
	}
	else {
		const double start = in.get_double("bias_center_start", 0., true), step = in.get_double("bias_center_step", 0., true);
		for(size_t k = 0; k < n_windows; k++) {
			centers.push_back(start + step * (double) k);
		}
	}
	kappas = in.get_doubles("bias_kappa", true);
	if(centers.size() != n_windows) {
		diag_error("(oxDNA_diag) %d bias centres for %d windows", (int) centers.size(), (int) n_windows);
	}
	if(kappas.size() != 1 && kappas.size() != n_windows) {
		diag_error("(oxDNA_diag) bias_kappa needs one value or one per window");
	}
}

Vec read_edges(DiagInput &in) {
	const double lo = in.get_double("bin_lo", 0., true), hi = in.get_double("bin_hi", 0., true), w = in.get_double("bin_width", 0., true);
	if(!(w > 0. && hi > lo)) {
		diag_error("(oxDNA_diag) need bin_hi > bin_lo and bin_width > 0");
	}
	Vec e;
	const int n = (int) std::ceil((hi - lo) / w - 1e-9);
	for(int i = 0; i <= n; i++) {
		e.push_back(lo + w * i);
	}
	return e;
}

// ---------------------------------------------------------------- task: windows (independent windows, no exchange)
void task_windows(DiagInput &in, JsonWriter &j) {
	const std::vector<std::string> files = in.get_list("window_files", true);
	const size_t column = (size_t) in.get_int("column", 1), skip = (size_t) in.get_int("skip", 0);
	const int threads = (int) in.get_int("threads", 1);
	Vec centers, kappas;
	read_bias(in, files.size(), centers, kappas);
	const Vec edges = read_edges(in);
	const size_t B = edges.size() - 1;
	Vec bc(B);
	for(size_t b = 0; b < B; b++) {
		bc[b] = 0.5 * (edges[b] + edges[b + 1]);
	}
	const Matrix u = harmonic_bias(centers, kappas, bc);
	Matrix counts(files.size(), B);
	Vec n_eff(files.size());
	std::vector<std::vector<int> > idx(files.size());
	j.value("task", "windows");
	j.begin_array("windows");
	std::vector<BlockHistograms> bh(files.size());
	for(size_t k = 0; k < files.size(); k++) {
		Vec x = read_series(files[k], column, skip);
		const EquilResult eq = detect_equilibration(x);
		x.erase(x.begin(), x.begin() + eq.t0);
		const TauResult t = tau_int(x);
		for(size_t i = 0; i < x.size(); i++) {
			const long pos = (long) (std::upper_bound(edges.begin(), edges.end(), x[i]) - edges.begin()) - 1;
			const int bin = (int) std::min<long>(std::max<long>(pos, 0), (long) B - 1);
			idx[k].push_back(bin);
			counts(k, (size_t) bin) += 1.;
		}
		n_eff[k] = t.ess();
		bh[k] = block_histograms(idx[k], B, t.tau);
		j.begin_object();
		j.value("file", files[k]);
		j.value("t0_chodera", eq.t0);
		j.value("n", x.size());
		j.value("mean", mean(x));
		j.value("tau_int", t.tau);
		j.value("ess", t.ess());
		j.value("block_plateau", block_average(x).plateau);
		j.value("half_drift_z", drift_test(x).drift_z);
		j.end_object();
	}
	j.end_array();
	const WhamResult w = wham(counts, u, nullptr, nullptr, 1e-10, threads);
	std::vector<size_t> occ;
	const MbarResult mb = mbar_from_histograms(counts, u, occ, threads);
	const Matrix ov = mb.overlap_matrix();
	Vec ovn;
	for(size_t k = 0; k + 1 < files.size(); k++) {
		ovn.push_back(std::min(ov(k, k + 1), ov(k + 1, k)));
	}
	j.value("wham_converged", w.info.converged);
	j.value("wham_connected", w.info.connected);
	j.array("bin_centers", bc);
	j.array("p", w.p);
	Vec F(B, INFINITY);
	double fmin = INFINITY;
	for(size_t b = 0; b < B; b++) {
		if(w.p[b] > 0.) {
			F[b] = -std::log(w.p[b]);
			fmin = std::min(fmin, F[b]);
		}
	}
	for(size_t b = 0; b < B; b++) {
		F[b] -= fmin;
	}
	j.array("free_energy_kT", F);
	j.array("overlap_neighbours_min", ovn);
	if(in.has("q_fold")) {
		const double qf = in.get_double("q_fold", 0.);
		const Vec offs = in.has("dg_offsets") ? in.get_doubles("dg_offsets") : Vec({-2., 0., 2.});
		const DeltaGScan sc = delta_g_scan(w.p, bc, qf, offs);
		j.begin_object("delta_g");
		j.array("offsets", sc.offsets);
		j.array("values_kT", sc.values);
		j.value("range_kT", sc.range);
		j.value("robust", sc.robust);
		Vec pm(B, 0.);
		const Vec uw = mb.unbiased_weights();
		for(size_t i = 0; i < occ.size(); i++) {
			pm[occ[i]] = uw[i];
		}
		double dm;
		j.value("mbar_kT", delta_g(pm, bc, qf, dm) ? dm : NAN);
		Vec qs;
		for(size_t i = 0; i < offs.size(); i++) {
			qs.push_back(qf + offs[i]);
		}
		const int nboot = (int) in.get_int("bootstrap_draws", 200);
		if(nboot > 0) {
			const std::vector<BootstrapInterval> bi = bayesian_bootstrap_dg(bh, u, bc, qs, nboot, (unsigned long long) in.get_int("bootstrap_seed", 0), &w.f, threads);
			j.begin_array("bootstrap");
			for(size_t i = 0; i < bi.size(); i++) {
				j.begin_object();
				j.value("q_fold", qs[i]);
				j.value("lo", bi[i].lo);
				j.value("hi", bi[i].hi);
				j.value("width", bi[i].width);
				j.value("frac_undefined", bi[i].frac_undefined);
				j.end_object();
			}
			j.end_array();
		}
		j.end_object();
	}
}

// ---------------------------------------------------------------- task: umbrella (exchange logs, full gates)
void task_umbrella(DiagInput &in, JsonWriter &j) {
	UmbrellaCell cell;
	const std::vector<std::string> logs = in.get_list("exchange_logs", true);
	std::vector<std::string> sides = in.get_list("exchange_sides", true), seeds;
	if(in.has("exchange_seeds")) {
		seeds = in.get_list("exchange_seeds");
	}
	if(sides.size() != logs.size() || (!seeds.empty() && seeds.size() != logs.size())) {
		diag_error("(oxDNA_diag) exchange_logs, exchange_sides and exchange_seeds must have the same length");
	}
	std::vector<std::string> labels = in.has("exchange_labels") ? in.get_list("exchange_labels") : std::vector<std::string>();
	for(size_t i = 0; i < logs.size(); i++) {
		UmbrellaSet s;
		s.label = labels.size() == logs.size() ? labels[i] : sides[i] + std::to_string(i + 1);
		s.side = sides[i];
		s.has_seed = !seeds.empty();
		s.seed = s.has_seed ? std::atoll(seeds[i].c_str()) : 0;
		s.log = read_exchange_log(logs[i]);
		if(s.log.n_windows != (cell.sets.empty() ? s.log.n_windows : cell.sets[0].log.n_windows)) {
			diag_error("(oxDNA_diag) %s has a different number of windows than the first log", logs[i].c_str());
		}
		cell.sets.push_back(s);
	}
	read_bias(in, cell.sets[0].log.n_windows, cell.centers, cell.kappas);
	cell.edges = read_edges(in);
	cell.q_fold = in.get_double("q_fold", 0., true);
	cell.q_fold_from_structure = in.get_bool("q_fold_from_structure", false);
	cell.lo = in.get_double("state_lo", 0., true);
	cell.hi = in.get_double("state_hi", 0., true);
	if(in.has("dg_offsets")) {
		cell.dg_offsets = in.get_doubles("dg_offsets");
	}
	if(in.has("committor_file")) {
		Vec k, n;
		read_shots(in.get_string("committor_file", ""), k, n);
		cell.has_committor = true;
		cell.committor = in.get_string("committor_mode", "ts_slice") == "flat" ? committor_flatness_test(k, n) : committor_ts_slice_test(k, n);
	}
	if(in.has("known_answer_reproduced")) {
		cell.has_controls = true;
		cell.known_answer = in.get_bool("known_answer_reproduced", false);
		cell.wrong_rule_detected = in.get_bool("wrong_rule_detected", false);
	}
	const Thresholds th = in.get_bool("calibrated_thresholds", false) ? calibrated_thresholds() : Thresholds();
	const int threads = (int) in.get_int("threads", 1);
	const CellAssessment out = assess_cell(cell, (int) in.get_int("bootstrap_draws", 200), (unsigned long long) in.get_int("bootstrap_seed", 0), th, threads);
	j.value("task", "umbrella");
	j.value("converged", out.converged);
	j.value("all_sets_pass", out.all_sets_pass);
	j.value("delta_g_spread_kT", out.delta_g_spread);
	j.begin_array("sets");
	for(size_t i = 0; i < out.sets.size(); i++) {
		const SetAssessment &s = out.sets[i];
		std::fprintf(stderr, "== set %s (burn %d)\n%s", s.label.c_str(), (int) s.burn, format_report(s.verdict).c_str());
		j.begin_object();
		j.value("label", s.label);
		j.value("burn", s.burn);
		j.value("delta_g_kT", s.delta_g);
		j.value("delta_g_mbar_kT", s.delta_g_mbar);
		j.array("delta_g_scan_values_kT", s.scan.values);
		j.value("delta_g_scan_range_kT", s.scan.range);
		j.value("bootstrap_lo", s.bootstrap_at_q_fold.lo);
		j.value("bootstrap_hi", s.bootstrap_at_q_fold.hi);
		j.array("tau_per_window", s.tau_per_window);
		j.array("ess_per_window", s.ess_per_window);
		j.array("block_plateau", s.block_plateau);
		j.array("t0_per_window", s.t0_per_window);
		j.value("label_trips_all_blocks", s.label_trips_all);
		j.value("label_trips_post_burn", s.label_trips_post_burn);
		j.value("label_traversals_all_blocks", s.label_traversals_all);
		j.value("label_traversals_post_burn", s.label_traversals_post_burn);
		j.array("thinned_counts", s.thinned_counts);
		j.array("p", s.p);
		write_verdict(j, s.verdict);
		j.end_object();
	}
	j.end_array();
}

// ---------------------------------------------------------------- task: histogram (VMMC hist file)
void task_histogram(DiagInput &in, JsonWriter &j) {
	Vec idx, wt, rw;
	read_histogram(in.get_string("histogram_file", "", true), idx, wt, rw);
	double tot = 0.;
	for(size_t i = 0; i < rw.size(); i++) {
		tot += rw[i];
	}
	Vec p(rw.size());
	for(size_t i = 0; i < rw.size(); i++) {
		p[i] = rw[i] / tot;
	}
	j.value("task", "histogram");
	j.array("index", idx);
	j.array("p_unbiased", p);
	if(in.has("q_fold")) {
		const DeltaGScan sc = delta_g_scan(p, idx, in.get_double("q_fold", 0.), in.has("dg_offsets") ? in.get_doubles("dg_offsets") : Vec({-1., 0., 1.}));
		j.array("delta_g_values_kT", sc.values);
		j.value("delta_g_range_kT", sc.range);
		j.value("delta_g_robust", sc.robust);
	}
}

// ---------------------------------------------------------------- task: markov
void task_markov(DiagInput &in, JsonWriter &j) {
	const std::vector<std::string> files = in.get_list("dtraj_files", true);
	std::vector<DTraj> trajs;
	int nmax = 0;
	for(size_t i = 0; i < files.size(); i++) {
		trajs.push_back(read_dtraj(files[i]));
		for(size_t t = 0; t < trajs.back().size(); t++) {
			if(trajs.back()[t] < 0) {
				diag_error("(oxDNA_diag) %s: negative state index", files[i].c_str());
			}
			nmax = std::max(nmax, trajs.back()[t] + 1);
		}
	}
	const size_t n_states = (size_t) in.get_int("n_states", nmax);
	const size_t lag = (size_t) in.get_int("lag", 1);
	const Matrix C = count_matrix(trajs, lag, n_states);
	const DetailedBalance db = detailed_balance_residual(C);
	const ChapmanKolmogorov ck = chapman_kolmogorov(trajs, lag, n_states);
	j.value("task", "markov");
	j.value("lag", lag);
	j.value("n_states", n_states);
	j.begin_object("detailed_balance");
	j.value("chi2", db.chi2);
	j.value("dof", db.dof);
	j.value("pvalue", db.pvalue);
	j.value("relative_residual", db.relative_residual);
	j.value("violated", db.violated);
	j.end_object();
	j.begin_object("chapman_kolmogorov");
	j.array("max_abs_z_per_k", ck.max_abs_z_per_k);
	j.value("max_abs_z", ck.max_abs_z);
	j.value("passed", ck.passed);
	j.end_object();
}

// ---------------------------------------------------------------- task: committor
void task_committor(DiagInput &in, JsonWriter &j) {
	Vec k, n;
	read_shots(in.get_string("shots_file", "", true), k, n);
	const CommittorTest ts = committor_ts_slice_test(k, n), fl = committor_flatness_test(k, n);
	j.value("task", "committor");
	j.begin_object("ts_slice");
	j.value("mean", ts.mean);
	j.value("true_variance", ts.true_variance);
	j.value("fraction_extreme", ts.fraction_extreme);
	j.value("shots_ok", ts.shots_ok);
	j.value("adequate", ts.adequate);
	j.end_object();
	j.begin_object("flat");
	j.array("histogram", fl.histogram);
	j.value("pvalue", fl.pvalue);
	j.value("adequate", fl.adequate);
	j.end_object();
}

// ---------------------------------------------------------------- task: selftest
int g_failures = 0;
void check(JsonWriter &j, const char *name, bool ok) {
	j.value(name, ok);
	if(!ok) {
		g_failures++;
		std::fprintf(stderr, "selftest FAILED: %s\n", name);
	}
}

void task_selftest(DiagInput &in, JsonWriter &j) {
	const int threads = (int) in.get_int("threads", 1);
	j.value("task", "selftest");
	j.begin_object("checks");
	// ESS of an AR(1) series with known tau
	const Vec x = ar1_series(100000, 0.9, 1);
	const TauResult t = tau_int(x);
	check(j, "ar1_tau_within_10_percent", std::fabs(t.tau - 19.) / 19. < 0.10);
	// negative control: two stuck chains in different basins are flagged
	Vec a(5000, -1.), b(5000, 1.);
	const Vec noise = ar1_series(5000, 0.5, 2);
	for(size_t i = 0; i < a.size(); i++) {
		a[i] += 0.01 * noise[i];
		b[i] += 0.01 * noise[i];
	}
	const TwoSidedResult ts = two_sided_test(std::vector<Vec>(2, a), std::vector<Vec>(2, b));
	check(j, "stuck_chains_flagged", !ts.agree && !ts.rhat_ok);
	// WHAM recovers the double-well profile, with a block-filter negative control
	const DoubleWell well;
	Vec centers;
	for(double c = -1.6; c < 1.601; c += 0.2) {
		centers.push_back(c);
	}
	const ExchangeLog good = window_exchange(well, centers, 20., 3000, 30, 3);
	const BiasFunction ub = harmonic_bias_function(centers, Vec(1, 20.));
	check(j, "swap_rule_ok_for_correct_rule", swap_rule_check(good, ub, 200).rule_ok);
	const ExchangeLog bad = window_exchange(well, centers, 20., 3000, 30, 3, Kernel::PER_MOVE, SwapRule::SIGN_FLIP);
	check(j, "wrong_swap_rule_detected", !swap_rule_check(bad, ub, 200).rule_ok);
	check(j, "coordinate_round_trips_for_good_sampler", round_trips_coordinate(good, -0.9, 0.9, 200).min >= 2);
	const Matrix pm = metropolis_window(DoubleWell{8., 1., 1.}, 0., 20., -1., 150, 100, 1, 0.25, 8);
	const Matrix bf = block_filter_window(DoubleWell{8., 1., 1.}, 0., 20., -1., 150, 100, 1, 0.25, 8);
	size_t pos_pm = 0, pos_bf = 0;
	for(size_t i = 0; i < pm.data.size(); i++) {
		pos_pm += pm.data[i] > 0.;
		pos_bf += bf.data[i] > 0.;
	}
	check(j, "block_filter_does_not_cross_per_move_does", pos_pm > pm.data.size() / 4 && pos_bf < pm.data.size() / 50);
	// Markov chain: Chapman-Kolmogorov passes for a Markov chain and fails for the lumped chain
	Matrix T;
	Vec pi;
	random_reversible_chain(5, 2, T, pi);
	check(j, "ck_passes_markov", chapman_kolmogorov(std::vector<DTraj>(1, simulate_chain(T, 60000, 5)), 1, 5).passed);
	check(j, "ck_fails_non_markov", !chapman_kolmogorov(std::vector<DTraj>(1, lumped_non_markov_chain(300000, 2)), 1, 2).passed);
	(void) threads;
	j.end_object();
	j.value("failures", g_failures);
}

// ---------------------------------------------------------------- task: toy_exchange (generator of example data)
void task_toy_exchange(DiagInput &in, JsonWriter &j) {
	const std::string prefix = in.get_string("toy_prefix", "", true);
	const DoubleWell well{in.get_double("toy_v0", 6.), 1., 1.};
	const size_t nw = (size_t) in.get_int("toy_windows", 13), nblocks = (size_t) in.get_int("toy_blocks", 3000), steps = (size_t) in.get_int("toy_steps", 30);
	const double kappa = in.get_double("toy_kappa", 30.), span = in.get_double("toy_span", 1.5);
	const unsigned long long seed = (unsigned long long) in.get_int("toy_seed", 1);
	const Kernel kernel = in.get_string("toy_kernel", "per_move") == "block_filter" ? Kernel::BLOCK_FILTER : Kernel::PER_MOVE;
	const std::string rule = in.get_string("toy_rule", "correct");
	const SwapRule sr = rule == "always" ? SwapRule::ALWAYS : (rule == "sign_flip" ? SwapRule::SIGN_FLIP : (rule == "half" ? SwapRule::HALF : SwapRule::CORRECT));
	Vec centers;
	for(size_t k = 0; k < nw; k++) {
		centers.push_back(-span + 2. * span * (double) k / (double) (nw - 1));
	}
	const char *labels[4] = {"folded1", "folded2", "unfolded1", "unfolded2"};
	std::string files, sides, labs, seeds;
	for(int i = 0; i < 4; i++) {
		const ExchangeLog log = window_exchange(well, centers, kappa, nblocks, steps, seed + (unsigned long long) i, kernel, sr, i < 2 ? 1. : -1.);
		const std::string fn = prefix + "_" + labels[i] + ".log";
		write_exchange_log(log, fn);
		files += (i ? ", " : "") + fn;
		sides += std::string(i ? ", " : "") + (i < 2 ? "folded" : "unfolded");
		labs += std::string(i ? ", " : "") + labels[i];
		seeds += (i ? ", " : "") + std::to_string(seed + (unsigned long long) i);
	}
	std::ofstream inp((prefix + ".in").c_str());
	inp << "task = umbrella\nexchange_logs = " << files << "\nexchange_sides = " << sides << "\nexchange_labels = " << labs << "\nexchange_seeds = " << seeds << "\n";
	inp << "bias_center_start = " << centers.front() << "\nbias_center_step = " << centers[1] - centers[0] << "\nbias_kappa = " << kappa << "\n";
	inp << "bin_lo = -2\nbin_hi = 2\nbin_width = 0.1\nq_fold = 0\nq_fold_from_structure = true\nstate_lo = -0.9\nstate_hi = 0.9\ndg_offsets = -0.2, 0, 0.2\n";
	j.value("task", "toy_exchange");
	j.value("input_file", prefix + ".in");
	j.value("windows", nw);
	j.value("blocks_per_log", nblocks);
}

void usage() {
	std::fprintf(stderr, "usage: oxDNA_diag input_file [key=value ...]\n"
			"       oxDNA_diag --help\n"
			"tasks (key `task`): timeseries | windows | umbrella | histogram | markov | committor | selftest | toy_exchange\n"
			"see docs/source/oxDNA_diag.md\n");
}

} // namespace

int main(int argc, char *argv[]) {
	if(argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
		usage();
		return argc < 2 ? 1 : 0;
	}
	try {
		DiagInput in;
		int first_override = 1;
		if(std::string(argv[1]).find('=') == std::string::npos) {
			in.read_file(argv[1]);
			first_override = 2;
		}
		for(int i = first_override; i < argc; i++) {
			const std::string a = argv[i];
			const size_t eq = a.find('=');
			if(eq == std::string::npos) {
				diag_error("(oxDNA_diag) command-line argument '%s' is not key=value", a.c_str());
			}
			in.set(trim(a.substr(0, eq)), trim(a.substr(eq + 1)));
		}
		const std::string task = in.get_string("task", "", true);
		const std::string output = in.get_string("output", "");
		std::ofstream fout;
		if(!output.empty()) {
			fout.open(output.c_str());
			if(!fout.good()) {
				diag_error("(oxDNA_diag) cannot write output file '%s'", output.c_str());
			}
		}
		std::ostream &os = output.empty() ? std::cout : fout;
		const auto t0 = std::chrono::steady_clock::now();
		JsonWriter j(os);
		j.begin_object();
		if(task == "timeseries") {
			task_timeseries(in, j);
		}
		else if(task == "windows") {
			task_windows(in, j);
		}
		else if(task == "umbrella") {
			task_umbrella(in, j);
		}
		else if(task == "histogram") {
			task_histogram(in, j);
		}
		else if(task == "markov") {
			task_markov(in, j);
		}
		else if(task == "committor") {
			task_committor(in, j);
		}
		else if(task == "toy_exchange") {
			task_toy_exchange(in, j);
		}
		else if(task == "selftest") {
			task_selftest(in, j);
		}
		else {
			diag_error("(oxDNA_diag) unknown task '%s'", task.c_str());
		}
		j.value("seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
		j.end_object();
		const std::vector<std::string> unused = in.unused_keys();
		for(size_t i = 0; i < unused.size(); i++) {
			std::fprintf(stderr, "oxDNA_diag: warning: input key '%s' was not used\n", unused[i].c_str());
		}
		return g_failures ? 2 : 0;
	}
	catch(const std::exception &e) {
		std::fprintf(stderr, "oxDNA_diag: error: %s\n", e.what());
		return 1;
	}
}
