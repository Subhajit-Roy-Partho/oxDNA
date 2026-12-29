/*
 * gates.h - evaluator of the pre-registered equilibrium-confirmation gates E1-E9
 * (C++ port of utils/enh_diag/gates.py; plan: <WORK>/plan/PLAN.md section 4, thresholds: PROTOCOL_diag.md).
 *
 * evaluate_gates() is a pure function of a GateResults struct of NUMBERS (built by assess.h from raw data, or filled by
 * another tool).  A gate whose input block is absent is "not evaluated" and blocks the overall verdict.
 */
#ifndef OXDIAG_GATES_H_
#define OXDIAG_GATES_H_

#include "util.h"

#include <string>
#include <utility>

namespace oxdiag {

struct Thresholds {
	int e1_min_starts_per_side = 2;
	double e1_z_max = 2., e1_ks_max = 0.2, e1_window_fraction = 0.90;
	double e2_drift_z_max = 1., e2_window_fraction = 1.;
	std::string e2_burn_in_method = "chodera";
	double e3_ess_min = 50., e3_run_length_over_tau_min = 20., e3_bin_count_min = 50., e3_bin_fraction = 1.;
	double e4_plateau_fraction = 1., e4_dg_ci_width_max = 2.;
	double e5_dF_max = 2., e5_wham_mbar_max = 0.5, e5_overlap_min = 0.03;
	double e6_range_max = 2.;
	double e8_swap_median_min = 0.2, e8_swap_pair_min = 0.05;
	int e8_round_trips_min = 2;
	std::string e8_round_trips_rule = "all"; ///< "all" = every replica (plan text), "median" = R1 GC
};
/// PROPOSAL (not the default): thresholds that account for the multiplicity of per-window checks, see PROTOCOL A4.
Thresholds calibrated_thresholds();

struct GateResults {
	// E1
	bool has_e1 = false;
	std::vector<std::pair<std::string, int> > e1_n_starts;
	bool e1_seeds_recorded = false;
	std::vector<std::pair<double, double> > e1_windows; ///< (z, ks)
	// E2
	bool has_e2 = false;
	std::string e2_burn_in_method;
	std::vector<std::pair<double, bool> > e2_windows; ///< (drift_z, equilibrated)
	// E3
	bool has_e3 = false;
	std::vector<std::pair<double, double> > e3_windows; ///< (ess, n_over_tau)
	Vec e3_bin_counts;                                 ///< thinned counts of the bins used for a free energy
	// E4
	bool has_e4 = false;
	std::vector<bool> e4_plateau;
	Vec e4_dg_ci_width; ///< NAN when undefined
	// E5
	bool has_e5 = false;
	double e5_half_dF_max = NAN, e5_seed_dF_max = NAN, e5_wham_mbar = NAN, e5_overlap_min = NAN;
	bool e5_has_seed = false;
	// E6
	bool has_e6 = false;
	double e6_range = NAN;
	bool e6_all_defined = false, e6_q_fold_from_structure = false;
	// E7
	bool has_committor = false, committor_adequate = false, committor_shots_ok = false;
	bool has_bic = false, bic_adequate = false;
	// E8
	bool has_e8 = false;
	std::string e8_method = "exchange";
	double e8_swap_median = NAN, e8_swap_min = NAN;
	double e8_trips_min = NAN, e8_trips_median = NAN;
	bool e8_rule_known = false, e8_rule_ok = true;
	int e8_n_flux_estimates = 0;
	bool e8_block_error_reported = false, e8_its_flat = false, e8_ck_pass = false;
	// E9
	bool has_e9 = false, e9_known_answer = false, e9_wrong_rule_detected = false;
};

struct GateVerdict {
	std::string name;
	int status = -1; ///< 1 pass, 0 fail, -1 not evaluated
	std::vector<std::string> reasons;
	std::vector<std::pair<std::string, double> > numbers;
};

struct Verdict {
	GateVerdict gate[9];
	bool all_pass = false;
	std::vector<std::string> failed, not_evaluated, passed;
};

Verdict evaluate_gates(const GateResults &r, const Thresholds &th = Thresholds());
/// One line per gate, e.g. "E2 FAIL  windows with half-drift z <= 1.0: 0.78 < 1.00".
std::string format_report(const Verdict &v);

}

#endif
