/*
 * gates.cpp - see gates.h.  Each gate collects human-readable reasons for every failed sub-check.
 */
#include "gates.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace oxdiag {

Thresholds calibrated_thresholds() {
	Thresholds t;
	t.e1_z_max = 3.;
	t.e2_drift_z_max = 3.;
	t.e3_bin_fraction = 0.8;
	t.e4_plateau_fraction = 0.8;
	return t;
}

namespace {

std::string fmt(const char *f, double a = 0., double b = 0., double c = 0.) {
	char buf[256];
	std::snprintf(buf, sizeof(buf), f, a, b, c);
	return buf;
}

bool finite(double v) {
	return std::isfinite(v);
}

void finish(GateVerdict &g, const char *name) {
	g.name = name;
	g.status = g.reasons.empty() ? 1 : 0;
}

void absent(GateVerdict &g, const char *name, const char *why) {
	g.name = name;
	g.status = -1;
	g.reasons.push_back(why);
}

void gate_e1(const GateResults &r, const Thresholds &th, GateVerdict &g) {
	if(!r.has_e1) {
		return absent(g, "E1", "no e1 input");
	}
	bool few = r.e1_n_starts.size() < 2;
	for(size_t i = 0; i < r.e1_n_starts.size(); i++) {
		few = few || r.e1_n_starts[i].second < th.e1_min_starts_per_side;
	}
	if(few) {
		g.reasons.push_back(fmt("fewer than %.0f independent starts on each side", th.e1_min_starts_per_side));
	}
	if(!r.e1_seeds_recorded) {
		g.reasons.push_back("seeds not recorded");
	}
	double frac = 0., zmax = NAN, ksmax = NAN;
	if(r.e1_windows.empty()) {
		g.reasons.push_back("no per-window comparison");
	}
	else {
		int good = 0;
		zmax = ksmax = 0.;
		for(size_t i = 0; i < r.e1_windows.size(); i++) {
			const double z = r.e1_windows[i].first, ks = r.e1_windows[i].second;
			good += (finite(z) && z <= th.e1_z_max && finite(ks) && ks <= th.e1_ks_max);
			zmax = std::max(zmax, z);
			ksmax = std::max(ksmax, ks);
		}
		frac = (double) good / (double) r.e1_windows.size();
		if(frac < th.e1_window_fraction) {
			g.reasons.push_back(fmt("windows with z <= %.1f and KS <= %.2f: %.2f", th.e1_z_max, th.e1_ks_max, frac) + fmt(" < %.2f", th.e1_window_fraction));
		}
	}
	g.numbers.push_back(std::make_pair("window_fraction_agree", frac));
	g.numbers.push_back(std::make_pair("max_z", zmax));
	g.numbers.push_back(std::make_pair("max_ks", ksmax));
	finish(g, "E1");
}

void gate_e2(const GateResults &r, const Thresholds &th, GateVerdict &g) {
	if(!r.has_e2) {
		return absent(g, "E2", "no e2 input");
	}
	if(r.e2_burn_in_method != th.e2_burn_in_method) {
		g.reasons.push_back("burn-in not by " + th.e2_burn_in_method + " detection (" + r.e2_burn_in_method + ")");
	}
	int noeq = 0, good = 0;
	double zmax = 0.;
	for(size_t i = 0; i < r.e2_windows.size(); i++) {
		noeq += !r.e2_windows[i].second;
		good += (finite(r.e2_windows[i].first) && r.e2_windows[i].first <= th.e2_drift_z_max);
		zmax = std::max(zmax, r.e2_windows[i].first);
	}
	if(noeq) {
		g.reasons.push_back(fmt("equilibration not detected (t0 at the search limit) in %.0f of %.0f windows", noeq, (double) r.e2_windows.size()));
	}
	const double frac = r.e2_windows.empty() ? 0. : (double) good / (double) r.e2_windows.size();
	if(r.e2_windows.empty()) {
		g.reasons.push_back("no drift values");
	}
	else if(frac < th.e2_window_fraction) {
		g.reasons.push_back(fmt("windows with half-drift z <= %.1f: %.2f", th.e2_drift_z_max, frac) + fmt(" < %.2f", th.e2_window_fraction));
	}
	g.numbers.push_back(std::make_pair("window_fraction_ok", frac));
	g.numbers.push_back(std::make_pair("max_drift_z", zmax));
	finish(g, "E2");
}

void gate_e3(const GateResults &r, const Thresholds &th, GateVerdict &g) {
	if(!r.has_e3) {
		return absent(g, "E3", "no e3 input");
	}
	if(r.e3_windows.empty()) {
		g.reasons.push_back("no window ESS");
	}
	double ess_min = INFINITY, run_min = INFINITY;
	int bad_ess = 0, bad_run = 0;
	for(size_t i = 0; i < r.e3_windows.size(); i++) {
		ess_min = std::min(ess_min, r.e3_windows[i].first);
		run_min = std::min(run_min, r.e3_windows[i].second);
		bad_ess += !(r.e3_windows[i].first >= th.e3_ess_min);
		bad_run += !(r.e3_windows[i].second >= th.e3_run_length_over_tau_min);
	}
	if(bad_ess) {
		g.reasons.push_back(fmt("%.0f of %.0f windows with ESS below the minimum (min %.1f)", bad_ess, (double) r.e3_windows.size(), ess_min));
	}
	if(bad_run) {
		g.reasons.push_back(fmt("%.0f of %.0f windows with N/tau below the minimum (min %.1f)", bad_run, (double) r.e3_windows.size(), run_min));
	}
	int bad_bins = 0;
	for(size_t i = 0; i < r.e3_bin_counts.size(); i++) {
		bad_bins += !(r.e3_bin_counts[i] >= th.e3_bin_count_min);
	}
	const double nb = (double) r.e3_bin_counts.size();
	if(r.e3_bin_counts.empty()) {
		g.reasons.push_back("no bin counts");
	}
	else if((nb - bad_bins) / nb < th.e3_bin_fraction) {
		g.reasons.push_back(fmt("%.0f of %.0f used bins with fewer than the minimum thinned samples", bad_bins, nb));
	}
	g.numbers.push_back(std::make_pair("ess_min", ess_min));
	g.numbers.push_back(std::make_pair("n_over_tau_min", run_min));
	g.numbers.push_back(std::make_pair("bins_below_count", (double) bad_bins));
	finish(g, "E3");
}

void gate_e4(const GateResults &r, const Thresholds &th, GateVerdict &g) {
	if(!r.has_e4) {
		return absent(g, "E4", "no e4 input");
	}
	if(r.e4_plateau.empty()) {
		g.reasons.push_back("no block-averaging result");
	}
	else {
		int ok = 0;
		for(size_t i = 0; i < r.e4_plateau.size(); i++) {
			ok += r.e4_plateau[i];
		}
		if((double) ok / (double) r.e4_plateau.size() < th.e4_plateau_fraction) {
			g.reasons.push_back(fmt("block-averaging plateau missing for %.0f of %.0f reported means", (double) r.e4_plateau.size() - ok, (double) r.e4_plateau.size()));
		}
		g.numbers.push_back(std::make_pair("n_plateau", (double) ok));
	}
	if(r.e4_dg_ci_width.empty()) {
		g.reasons.push_back("no delta-G bootstrap interval");
	}
	for(size_t i = 0; i < r.e4_dg_ci_width.size(); i++) {
		const double w = r.e4_dg_ci_width[i];
		if(!finite(w)) {
			g.reasons.push_back("delta-G interval undefined");
		}
		else if(w > th.e4_dg_ci_width_max) {
			g.reasons.push_back(fmt("delta-G 95%% interval width %.2f kT > %.1f", w, th.e4_dg_ci_width_max));
		}
		g.numbers.push_back(std::make_pair("dg_ci_width", w));
	}
	finish(g, "E4");
}

void check_upper(GateVerdict &g, double v, double thr, const char *label) {
	if(!finite(v)) {
		g.reasons.push_back(std::string(label) + " undefined");
	}
	else if(v > thr) {
		g.reasons.push_back(fmt((std::string(label) + " = %.3g > %g").c_str(), v, thr));
	}
}

void gate_e5(const GateResults &r, const Thresholds &th, GateVerdict &g) {
	if(!r.has_e5) {
		return absent(g, "E5", "no e5 input");
	}
	check_upper(g, r.e5_half_dF_max, th.e5_dF_max, "max |dF| between halves (kT)");
	if(r.e5_has_seed) {
		check_upper(g, r.e5_seed_dF_max, th.e5_dF_max, "max |dF| between seeds (kT)");
	}
	check_upper(g, r.e5_wham_mbar, th.e5_wham_mbar_max, "|dG WHAM - dG MBAR| (kT)");
	if(!finite(r.e5_overlap_min)) {
		g.reasons.push_back("min neighbour overlap undefined");
	}
	else if(r.e5_overlap_min < th.e5_overlap_min) {
		g.reasons.push_back(fmt("min neighbour overlap = %.3g < %g", r.e5_overlap_min, th.e5_overlap_min));
	}
	g.numbers.push_back(std::make_pair("half_dF_max", r.e5_half_dF_max));
	g.numbers.push_back(std::make_pair("wham_mbar_dG_diff", r.e5_wham_mbar));
	g.numbers.push_back(std::make_pair("overlap_min", r.e5_overlap_min));
	finish(g, "E5");
}

void gate_e6(const GateResults &r, const Thresholds &th, GateVerdict &g) {
	if(!r.has_e6) {
		return absent(g, "E6", "no e6 input");
	}
	if(!r.e6_q_fold_from_structure) {
		g.reasons.push_back("q_fold not defined from the structure");
	}
	if(!r.e6_all_defined) {
		g.reasons.push_back("delta-G undefined at some threshold (empty state)");
	}
	else if(!finite(r.e6_range) || r.e6_range > th.e6_range_max) {
		g.reasons.push_back(fmt("delta-G range over q_fold +-2 = %.3g kT > %g", r.e6_range, th.e6_range_max));
	}
	g.numbers.push_back(std::make_pair("range", r.e6_range));
	finish(g, "E6");
}

void gate_e7(const GateResults &r, GateVerdict &g) {
	if(!r.has_committor && !r.has_bic) {
		return absent(g, "E7", "neither committor test nor BIC screening supplied");
	}
	const bool ok = (r.has_committor && r.committor_adequate && r.committor_shots_ok) || (r.has_bic && r.bic_adequate);
	if(!ok) {
		g.reasons.push_back("coordinate not sufficient");
	}
	finish(g, "E7");
}

void gate_e8(const GateResults &r, const Thresholds &th, GateVerdict &g) {
	if(!r.has_e8) {
		return absent(g, "E8", "no e8 input");
	}
	if(r.e8_method == "exchange") {
		if(!(finite(r.e8_swap_median) && r.e8_swap_median >= th.e8_swap_median_min)) {
			g.reasons.push_back(fmt("median swap acceptance %.3g < %g", r.e8_swap_median, th.e8_swap_median_min));
		}
		if(!(finite(r.e8_swap_min) && r.e8_swap_min >= th.e8_swap_pair_min)) {
			g.reasons.push_back(fmt("minimum pair acceptance %.3g < %g", r.e8_swap_min, th.e8_swap_pair_min));
		}
		const double v = th.e8_round_trips_rule == "all" ? r.e8_trips_min : r.e8_trips_median;
		if(!finite(v) || v < th.e8_round_trips_min) {
			g.reasons.push_back(fmt("coordinate-space round trips = %.3g < %.0f", v, (double) th.e8_round_trips_min));
		}
		if(r.e8_rule_known && !r.e8_rule_ok) {
			g.reasons.push_back("swap-rule check failed");
		}
		g.numbers.push_back(std::make_pair("swap_median", r.e8_swap_median));
		g.numbers.push_back(std::make_pair("swap_min", r.e8_swap_min));
		g.numbers.push_back(std::make_pair("round_trips_min", r.e8_trips_min));
	}
	else if(r.e8_method == "ffs") {
		if(r.e8_n_flux_estimates < 2) {
			g.reasons.push_back("fewer than 2 independent flux estimates");
		}
		if(!r.e8_block_error_reported) {
			g.reasons.push_back("no block error on interface probabilities");
		}
	}
	else if(r.e8_method == "msm") {
		if(!r.e8_its_flat) {
			g.reasons.push_back("implied timescales not flat in lag");
		}
		if(!r.e8_ck_pass) {
			g.reasons.push_back("Chapman-Kolmogorov test failed");
		}
	}
	else {
		return absent(g, "E8", "unknown e8 method");
	}
	finish(g, "E8");
}

void gate_e9(const GateResults &r, GateVerdict &g) {
	if(!r.has_e9) {
		return absent(g, "E9", "no e9 input");
	}
	if(!r.e9_known_answer) {
		g.reasons.push_back("known answer not reproduced");
	}
	if(!r.e9_wrong_rule_detected) {
		g.reasons.push_back("deliberately wrong rule not detected");
	}
	finish(g, "E9");
}

} // namespace

Verdict evaluate_gates(const GateResults &r, const Thresholds &th) {
	Verdict v;
	gate_e1(r, th, v.gate[0]);
	gate_e2(r, th, v.gate[1]);
	gate_e3(r, th, v.gate[2]);
	gate_e4(r, th, v.gate[3]);
	gate_e5(r, th, v.gate[4]);
	gate_e6(r, th, v.gate[5]);
	gate_e7(r, v.gate[6]);
	gate_e8(r, th, v.gate[7]);
	gate_e9(r, v.gate[8]);
	for(int i = 0; i < 9; i++) {
		const std::string name = "E" + std::to_string(i + 1);
		v.gate[i].name = name;
		if(v.gate[i].status == 0) {
			v.failed.push_back(name);
		}
		else if(v.gate[i].status < 0) {
			v.not_evaluated.push_back(name);
		}
		else {
			v.passed.push_back(name);
		}
	}
	v.all_pass = v.failed.empty() && v.not_evaluated.empty();
	return v;
}

std::string format_report(const Verdict &v) {
	std::string out;
	for(int i = 0; i < 9; i++) {
		const GateVerdict &g = v.gate[i];
		out += g.name + (g.status == 1 ? " PASS  " : (g.status == 0 ? " FAIL  " : " n/e   "));
		for(size_t j = 0; j < g.reasons.size(); j++) {
			out += (j ? "; " : "") + g.reasons[j];
		}
		out += "\n";
	}
	out += std::string("ALL PASS: ") + (v.all_pass ? "true" : "false") + "\n";
	return out;
}

}
