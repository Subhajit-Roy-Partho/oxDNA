/**
 * @file Markov.h
 *
 * Markov state model estimation from discrete trajectories (C++ port of utils/enh_msm/{counts,estimate}.py,
 * which is the reference implementation these functions are tested against).
 *
 *  - count_matrix:   transition counts at lag tau with a sliding (overlapping) or strided window
 *  - strongly_connected_sets: communicating classes of the count graph (Tarjan)
 *  - reversible_mle: reversible maximum-likelihood transition matrix (fixed-point iteration of
 *                    Bowman et al. 2009 / Prinz et al. 2011)
 *  - MSM:            transition matrix + stationary distribution on the largest connected set,
 *                    eigenvalues (symmetrised problem + Jacobi), implied timescales
 */
#ifndef MSM_MARKOV_H_
#define MSM_MARKOV_H_

#include "LinearAlgebra.h"

#include <vector>

namespace msm {

using DTraj = std::vector<int>;
/// A (possibly bootstrap-resampled) set of trajectories; pointers avoid copying the data.
using DTrajSet = std::vector<const DTraj *>;

DTrajSet as_set(const std::vector<DTraj> &trajs);

/// number of states = largest label + 1
int number_of_states(const DTrajSet &trajs);

/// frames per state (negative labels = unassigned are ignored)
std::vector<long long> state_counts(const DTrajSet &trajs, int n_states);

/// C[i][j] = #(x_t = i, x_{t+lag} = j); no pair crosses a trajectory boundary
Matrix count_matrix(const DTrajSet &trajs, int lag, int n_states, bool sliding = true);

/// Strongly connected components of {c > 0}, sorted by total internal count, largest first.
std::vector<std::vector<int>> strongly_connected_sets(const Matrix &c);

/// Reversible MLE on a count matrix whose rows all have counts (SQUAREM-accelerated fixed point, see Markov.cpp). Returns the number of map evaluations;
/// throws oxDNAException if a row has no counts.
int reversible_mle(const Matrix &c, Matrix &t, std::vector<double> &pi, int maxiter = 200000, double tol = 1e-11, bool accelerate = true);

struct MSM {
	Matrix transition_matrix;       ///< on the active set, rows sum to 1
	std::vector<double> pi;         ///< stationary distribution on the active set
	std::vector<int> active_set;    ///< original state labels of the active set (sorted)
	int n_states = 0;               ///< size of the full discretisation
	int lag = 1;                    ///< lag in frames
	double dt = 1.;                 ///< physical time per frame
	Matrix counts;                  ///< full count matrix
	int mle_iterations = 0;

	/// estimate on the given active set (nullptr: largest strongly connected set)
	static MSM from_counts(const Matrix &c, int lag, double dt, const std::vector<int> *active = nullptr);
	static MSM estimate(const DTrajSet &trajs, int lag, double dt, int n_states, bool sliding = true);

	double lag_time() const { return lag * dt; }
	/// the k largest eigenvalues (the first is 1)
	std::vector<double> eigenvalues(int k) const;
	/// right eigenvectors normalised to <psi_i, psi_j>_pi = delta_ij, column k = k-th eigenvalue
	void eigen(int k, std::vector<double> &values, Matrix &right_vectors) const;
	/// implied timescales -lag dt / ln(lambda_i), i = 1..k (NaN for lambda <= 0, +inf for lambda >= 1)
	std::vector<double> timescales(int k) const;
	std::vector<double> pi_full() const;
	double active_fraction() const;
	/// position of a full-space state label in the active set, -1 if absent
	int local_index(int state) const;
};

}

#endif /* MSM_MARKOV_H_ */
