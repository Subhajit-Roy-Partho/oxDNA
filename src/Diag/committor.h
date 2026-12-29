/*
 * committor.h - committor diagnostics from shooting results (C++ port of utils/enh_diag/committor.py, C16).
 * Input: k[j] successes (reached B first) out of n[j] shots from configuration j.
 */
#ifndef OXDIAG_COMMITTOR_H_
#define OXDIAG_COMMITTOR_H_

#include "util.h"

#include <string>

namespace oxdiag {

/// Variance of the TRUE committor among configurations: var(pB_hat) - mean(pB_hat (1 - pB_hat) / (n - 1)).
double committor_excess_variance(const Vec &k, const Vec &n);

struct CommittorTest {
	std::string mode;
	double mean = NAN, true_variance = NAN, fraction_extreme = NAN, chi2 = NAN, pvalue = NAN;
	int min_shots = 0, n_configs = 0;
	bool shots_ok = false, adequate = false;
	Vec histogram;
};
/// Shooting from a putative transition-state isosurface: a good coordinate gives a distribution peaked at 1/2.
CommittorTest committor_ts_slice_test(const Vec &k, const Vec &n, double mean_tol = 0.1, double var_max = 0.04, double min_shots = 50);
/// Configurations from the transition-path ensemble: for a good coordinate pB is flat (chi-square vs uniform).
CommittorTest committor_flatness_test(const Vec &k, const Vec &n, int n_bins = 5, double p_min = 0.01, double min_shots = 50);

struct BicRow {
	std::vector<std::string> subset;
	int n_params = 0;
	double neg_loglik = 0, bic = 0;
};
struct BicScreening {
	std::vector<BicRow> table; ///< sorted by BIC
	BicRow best;
	double null_bic = 0, delta_bic_vs_null = 0;
	bool informative = false;
};
/// BIC screening of candidate coordinates (columns of `candidates`, one row per configuration): fits
/// pB = (1 + tanh(a0 + sum a_i q_i)) / 2 for every subset of up to `max_size` coordinates.
BicScreening bic_screening(const Matrix &candidates, const Vec &k, const Vec &n, const std::vector<std::string> &names, int max_size = 3, double delta_bic_min = 10.);
bool coordinate_adequate(const std::vector<std::string> &used, const BicScreening &s);

}

#endif
