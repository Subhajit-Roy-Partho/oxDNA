/*
 * exchange.h - window-exchange (replica exchange in a bias parameter) diagnostics
 * (C++ port of utils/enh_diag/exchange.py, PROTOCOL_diag.md C12-C14).
 *
 * Log model, the same as the text format read by io.h:
 *   x(b, w)       coordinate of the configuration in window w at the END of block b, BEFORE the swap step of block b
 *   assign(b, w)  replica that sits in window w AFTER the swap step of block b
 * Replicas start in window = replica index.  Swap trials of block b act on the pairs (k, k+1) with
 * k = (b + parity_start) % 2, +2, ...  Swap trials and outcomes are reconstructed from the assignment alone.
 */
#ifndef OXDIAG_EXCHANGE_H_
#define OXDIAG_EXCHANGE_H_

#include "util.h"

#include <functional>

namespace oxdiag {

struct ExchangeLog {
	size_t n_blocks = 0, n_windows = 0;
	int parity_start = 0;
	Matrix x;               ///< (n_blocks, n_windows)
	std::vector<int> assign; ///< (n_blocks * n_windows), row-major

	ExchangeLog() {}
	ExchangeLog(size_t nb, size_t nw, int parity = 0) : n_blocks(nb), n_windows(nw), parity_start(parity), x(nb, nw), assign(nb * nw, 0) {}
	int &a(size_t b, size_t w) { return assign[b * n_windows + w]; }
	int a(size_t b, size_t w) const { return assign[b * n_windows + w]; }
	/// replica in window w before the swap step of block b
	int pre(size_t b, size_t w) const { return b == 0 ? (int) w : a(b - 1, w); }
	bool attempted(size_t b, size_t k) const { return ((b + (size_t) parity_start) % 2) == (k % 2); }
	bool accepted(size_t b, size_t k) const;
	/// coordinate of replica r at block b (pre-swap sample), matrix (n_blocks, n_windows) indexed [b][r]
	Matrix replica_series() const;
	/// window label of replica r after block b, matrix indexed [b][r]
	std::vector<int> replica_window_path() const;
};

struct SwapAcceptance {
	Vec per_pair;
	std::vector<size_t> n_attempts;
	double median = NAN, min = NAN;
	int n_pairs_without_trials = 0;
};
SwapAcceptance swap_acceptance(const ExchangeLog &log, size_t burn = 0);

/// Complete excursions lo -> hi -> lo; only excursions that START at or after `burn` count.
int count_round_trips(const Vec &series, double lo, double hi, size_t burn = 0);
/// One-way end-to-end traversals ("last visited lo" <-> "last visited hi").
int count_traversals(const Vec &series, double lo, double hi, size_t burn = 0);

struct RoundTrips {
	std::vector<int> per_replica;
	double median = 0;
	int min = 0, max = 0, total = 0, traversals_total = 0;
	int replicas_visiting_both = 0;
	double max_coordinate = NAN, min_coordinate = NAN;
};
/// Round trips of every replica in COORDINATE space (PROTOCOL C12).
RoundTrips round_trips_coordinate(const ExchangeLog &log, double lo, double hi, size_t burn = 0);
/// Round trips in window-label space (window 0 -> top -> 0), for comparison with older gates only.
RoundTrips round_trips_label(const ExchangeLog &log, size_t burn = 0);

/// Reduced bias energy of window k at coordinate x.
typedef std::function<double(int, double)> BiasFunction;
BiasFunction harmonic_bias_function(const Vec &centers, const Vec &kappas);

struct SwapRuleCheck {
	double observed = 0, predicted = 0, z = 0, relative_gap = 0, worst_pair_abs_z = 0, worst_bin_abs_z = 0;
	size_t n_trials = 0;
	bool rule_ok = true;
};
/// Recompute min(1, exp(lr)) for every executed swap trial and compare with the outcome (PROTOCOL C14, A2).
SwapRuleCheck swap_rule_check(const ExchangeLog &log, const BiasFunction &u, size_t burn = 0, double z_max = 4., double rel_max = 0.05);

}

#endif
