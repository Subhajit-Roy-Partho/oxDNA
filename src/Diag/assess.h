/*
 * assess.h - from raw window-exchange / umbrella logs to the gate verdicts E1-E9
 * (C++ port of utils/enh_diag/assess.py).
 *
 * A "cell" is one system with several independent sets (runs), at least two started from each side of the transition.
 * For every set: Chodera burn-in per window, per-window drift, ESS, block-averaging plateau, WHAM and MBAR profiles
 * (full run, halves), thinned bin counts, delta-G with threshold scan and Bayesian-bootstrap interval, swap
 * acceptance, coordinate-space round trips and the swap-rule check.  E1 (two sides) and the between-seed part of E5 are
 * cell-level quantities attached to every set.  The per-window analyses and the bootstrap run on `threads` threads.
 */
#ifndef OXDIAG_ASSESS_H_
#define OXDIAG_ASSESS_H_

#include "committor.h"
#include "exchange.h"
#include "freeenergy.h"
#include "gates.h"
#include "timeseries.h"

#include <string>

namespace oxdiag {

struct UmbrellaSet {
	std::string label, side;
	bool has_seed = false;
	long long seed = 0;
	ExchangeLog log;
};

struct UmbrellaCell {
	std::vector<UmbrellaSet> sets;
	Vec centers, kappas;  ///< harmonic windows, u_k(x) = kappa_k (x - c_k)^2 / 2
	Vec edges;            ///< bin edges of the coordinate (n_bins + 1)
	double q_fold = 0.;
	bool q_fold_from_structure = false;
	double lo = 0., hi = 0.; ///< structure-defined state boundaries for round trips
	Vec dg_offsets = {-2., 0., 2.};
	bool has_committor = false;
	CommittorTest committor;
	bool has_bic = false, bic_adequate = false;
	bool has_controls = false, known_answer = false, wrong_rule_detected = false;
	double used_bin_mass = 1e-3, bin_ess_min_for_profiles = 30.;

	size_t n_bins() const { return edges.size() - 1; }
	Vec bin_centers() const;
	size_t bin_index(double x) const;
};

struct SetAssessment {
	std::string label;
	GateResults results;
	Verdict verdict;
	// details used for reports and comparisons with the reference implementation
	size_t burn = 0;
	std::vector<size_t> t0_per_window;
	bool delta_g_defined = false, delta_g_mbar_defined = false;
	double delta_g = NAN, delta_g_mbar = NAN;
	DeltaGScan scan;
	BootstrapInterval bootstrap_at_q_fold;
	Vec tau_per_window, ess_per_window, p, thinned_counts;
	std::vector<bool> block_plateau;
	int label_trips_all = 0, label_trips_post_burn = 0, label_traversals_all = 0, label_traversals_post_burn = 0;
	bool wham_converged = false;
};

struct CellAssessment {
	std::vector<SetAssessment> sets;
	bool converged = false, all_sets_pass = false;
	double delta_g_spread = NAN;
};

CellAssessment assess_cell(const UmbrellaCell &cell, int n_boot = 200, unsigned long long seed = 0, const Thresholds &th = Thresholds(), int threads = 1);

}

#endif
