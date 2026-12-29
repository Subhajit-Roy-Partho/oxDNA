/*
 * markov.h - count matrices, detailed-balance residual and Chapman-Kolmogorov test
 * (C++ port of utils/enh_diag/markov.py, PROTOCOL_diag.md C15, C17).  Validation controls only; the MSM estimator
 * itself belongs to the MSM lane.
 */
#ifndef OXDIAG_MARKOV_H_
#define OXDIAG_MARKOV_H_

#include "util.h"

namespace oxdiag {

typedef std::vector<int> DTraj;

/// Transition counts C(i, j) at `lag`, from one or several discrete trajectories (sliding windows by default).
Matrix count_matrix(const std::vector<DTraj> &trajs, size_t lag, size_t n_states, bool sliding = true);
Matrix row_stochastic(const Matrix &C);
Matrix matrix_power(const Matrix &T, int k);
Vec stationary_distribution(const Matrix &T);

struct DetailedBalance {
	double chi2 = 0, pvalue = NAN, relative_residual = NAN, max_abs_z = NAN;
	int dof = 0;
	bool violated = false;
};
/// For a reversible stationary chain E[C_ij] = E[C_ji]; chi-square screen with p < p_flag flagged.  Note: on a line
/// (birth-death chains) the counts are symmetric for any rates, so only cycles can be detected.
DetailedBalance detailed_balance_residual(const Matrix &C, double p_flag = 0.01);

struct ChapmanKolmogorov {
	Vec max_abs_z_per_k, max_abs_diff_per_k;
	double max_abs_z = 0;
	bool passed = false;
};
ChapmanKolmogorov chapman_kolmogorov(const std::vector<DTraj> &trajs, size_t lag, size_t n_states, const std::vector<int> &ks = {2, 3, 4}, double z_max = 4., double min_count = 20.);

}

#endif
