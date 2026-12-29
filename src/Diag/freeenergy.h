/*
 * freeenergy.h - WHAM, MBAR, overlap matrix, delta-G with threshold scan and Bayesian bootstrap
 * (C++ port of utils/enh_diag/freeenergy.py, PROTOCOL_diag.md C9-C11).
 *
 * Energies are reduced (kT).  u(k, b) is the reduced BIAS energy of window k at bin b (= -log W_k(b)); the unbiased
 * free energy is F = -ln p.  WHAM and MBAR share one solver: Newton's method with backtracking on the convex dual
 *     S(f) = sum_n w_n ln sum_k N_k exp(f_k - u_kn) - sum_k N_k f_k ,
 * with the gauge f_0 = 0.  WHAM works on histogram bins (samples = occupied bins, multiplicity = count), MBAR on
 * individual samples; with identical data the two coincide, which is a built-in cross-check of the code.
 */
#ifndef OXDIAG_FREEENERGY_H_
#define OXDIAG_FREEENERGY_H_

#include "util.h"

namespace oxdiag {

/// u(k, x) = 0.5 kappa_k (x - c_k)^2 on a set of points.
Matrix harmonic_bias(const Vec &centers, const Vec &kappas, const Vec &x);

struct SolverInfo {
	bool converged = false;
	double grad_norm = 0.; ///< max_k |dS/df_k| / sum(N_k)
	int n_iter = 0;
	bool connected = true; ///< Hessian non-degenerate: the windows overlap into one connected set
};

struct WhamResult {
	Vec p; ///< unbiased probability per bin (sums to 1, 0 where nothing was sampled)
	Vec f; ///< window free energies, gauge f_0 = 0
	SolverInfo info;
};

/// WHAM on histograms counts(k, b) with bias u(k, b).  `n_eff` (optional, size K) rescales each window to that many
/// independent samples; `f0` warm-starts the solver.
WhamResult wham(const Matrix &counts, const Matrix &u, const Vec *n_eff = nullptr, const Vec *f0 = nullptr, double tol = 1e-10, int threads = 1);

struct MbarResult {
	Vec f, n_k, log_denominator, weights;
	Matrix u;
	SolverInfo info;

	/// Normalised weights of the samples in the unbiased ensemble (u = 0).
	Vec unbiased_weights() const;
	/// O_ij = sum_n N_j W_ni W_nj, W_ni = exp(f_i - u_in) / D_n; rows sum to 1.
	Matrix overlap_matrix() const;
};

/// MBAR on samples: u_kn (K x n), n_k samples drawn from each state, weights = sample multiplicities (optional).
MbarResult mbar(const Matrix &u_kn, const Vec &n_k, const Vec *weights = nullptr, double tol = 1e-10, int threads = 1);
/// Collapse histograms to weighted unique samples (occupied bins) and run MBAR; `occupied` receives the bin indices.
MbarResult mbar_from_histograms(const Matrix &counts, const Matrix &u, std::vector<size_t> &occupied, int threads = 1);

/// -ln(P(q >= q_fold) / P(q < q_fold)) in kT; returns false when either side has no probability.
bool delta_g(const Vec &p, const Vec &q, double q_fold, double &out);

struct DeltaGScan {
	std::vector<double> offsets, values; ///< NAN where undefined
	bool all_defined = false, robust = false;
	double range = NAN;
};
/// Delta-G at q_fold + offsets; robust = all defined and range <= max_range (plan gate E6).
DeltaGScan delta_g_scan(const Vec &p, const Vec &q, double q_fold, const Vec &offsets, double max_range = 2.);

/// Block histograms of one window's bin-index series (blocks of ceil(2 tau) samples, at least 10 blocks if possible).
struct BlockHistograms {
	Matrix hist; ///< (n_blocks, n_bins)
	size_t block_length = 1;
	bool ess_limited = false;
};
BlockHistograms block_histograms(const std::vector<int> &bin_series, size_t n_bins, double tau);

struct BootstrapInterval {
	bool valid = false; ///< at least 20 defined draws
	double lo = NAN, hi = NAN, width = NAN, median = NAN, frac_undefined = 0.;
	int n_defined = 0;
};

/// Bayesian bootstrap (Dirichlet(1) weights over blocks of every window) of delta-G at each threshold.  The draw index
/// seeds its own random stream, so the result does not depend on the number of threads.
std::vector<BootstrapInterval> bayesian_bootstrap_dg(const std::vector<BlockHistograms> &blocks, const Matrix &u, const Vec &q, const Vec &q_folds, int n_boot, unsigned long long seed, const Vec *f0 = nullptr, int threads = 1);

/// max |F1 - F2| (kT) on `mask` bins after renormalising both profiles on the mask; inf if a masked bin is empty.
double profile_max_difference(const Vec &p1, const Vec &p2, const std::vector<bool> &mask);

}

#endif
