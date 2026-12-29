/*
 * timeseries.h - time-series diagnostics (C++ port of utils/enh_diag/timeseries.py, PROTOCOL_diag.md C1-C8).
 *
 * Integrated autocorrelation time with Sokal's automatic window and the effective sample size, block averaging
 * with a plateau check, Chodera equilibration detection, split R-hat, KS distance / Jensen-Shannon divergence,
 * the two-sided (folded-start versus unfolded-start) agreement test and the half-drift test.
 * All thresholds are HYPOTHESES documented in utils/enh_diag/PROTOCOL_diag.md.
 */
#ifndef OXDIAG_TIMESERIES_H_
#define OXDIAG_TIMESERIES_H_

#include "util.h"

namespace oxdiag {

struct TauResult {
	double tau = 1.;       ///< integrated autocorrelation time in samples (>= 1)
	size_t window = 0;     ///< summation window M of the Sokal rule
	bool window_found = false;
	bool reliable = false; ///< window found and N >= 50 tau
	bool constant = false; ///< zero variance: tau = N, ESS = 1
	size_t n = 0;
	double ess() const { return (double) n / tau; }
};

/// Sokal automatic windowing: smallest M with M >= c * tau(M).
/// `level_hint` (optional, in/out) is a pure speed hint for repeated calls on similar series: 0 = start with direct summation,
/// 1 = FFT up to n/3 lags, 2 = full FFT.  It is raised to the level that was needed and never changes the result.
TauResult tau_int(const Vec &x, double c = 5., int *level_hint = nullptr);
/// Stride giving approximately independent samples, ceil(2 tau).
size_t thin_stride(double tau);
/// Standard error of the mean from the ESS (0 for a constant series).
double sem_ess(const Vec &x, double c = 5.);

struct BlockResult {
	std::vector<size_t> block_size, n_blocks;
	Vec sem;
	double naive_sem = NAN;
	bool plateau = false;
	double sem_plateau = NAN, spread = NAN, tolerance = NAN;
	int usable_levels = 0;
	bool has_plateau_value = false;
};

/// Flyvbjerg-Petersen blocking by halving, plateau rule of PROTOCOL C5.
BlockResult block_average(const Vec &x, int min_blocks = 16, double rel_tol = 0.10, double noise_sigmas = 2.0);

struct EquilResult {
	size_t t0 = 0;
	double g = 1., neff = 1.;
	bool at_limit = false; ///< maximising t0 sits at the search limit: equilibration not detected
};

/// Chodera (2016): t0 maximising Neff = (N - t0) / g(t0), searched on <= n_candidates points of [0, max_frac N].
EquilResult detect_equilibration(const Vec &x, int n_candidates = 100, double max_frac = 0.5, double c = 5.);

struct RhatResult {
	double rhat = NAN, classic = NAN, bulk = NAN, folded = NAN;
};

/// Split R-hat (classic, rank-normalised bulk and folded); rhat = max(bulk, folded). Chains are truncated to equal length.
RhatResult split_rhat(const std::vector<Vec> &chains);

double ks_distance(const Vec &a, const Vec &b);
/// Jensen-Shannon divergence in bits, on `bins` common bins.
double jsd(const Vec &a, const Vec &b, int bins = 40);

struct TwoSidedResult {
	double mean_a = 0, mean_b = 0, sem_a = 0, sem_b = 0, z = 0, ks = 0, ks_noise95 = 0, jsd = 0, rhat = NAN, rhat_classic = NAN;
	double ess_a = 0, ess_b = 0;
	bool z_ok = false, ks_ok = false, rhat_ok = false, agree = false;
};

TwoSidedResult two_sided_test(const std::vector<Vec> &side_a, const std::vector<Vec> &side_b, double z_max = 2., double ks_max = 0.2, double rhat_max = 1.05);

struct DriftResult {
	double mean_first = 0, mean_second = 0, sem_first = 0, sem_second = 0, drift_z = 0, sd = 0;
	bool ok = false;
};

DriftResult drift_test(const Vec &x, double z_max = 1., double c = 5.);

}

#endif
