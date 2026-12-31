/*
 * toy.h - toy system B8 and random-process generators used as validation fixtures
 * (C++ port of the relevant parts of utils/enh_diag/toy.py).
 *
 * DoubleWell: V(x) = v0 (x^2 - 1)^2 in units of kT, overdamped diffusion constant D, with exact quantities
 * (equilibrium p(x), mean first-passage time, committor) by quadrature; per-move biased Metropolis windows, the block
 * accept/reject filter on the UNBIASED kernel (the design that failed in an earlier run) and a window-exchange sampler with
 * selectable (also deliberately wrong) swap rules; reversible Markov chains with known transition matrix and a hidden-state
 * lumped chain that is not Markov.  All generators take an explicit seed (std::mt19937_64) and are deterministic; the
 * random streams differ from numpy's, so comparisons with the Python reference are statistical, never bit-wise.
 */
#ifndef OXDIAG_TOY_H_
#define OXDIAG_TOY_H_

#include "exchange.h"
#include "markov.h"

namespace oxdiag {

struct DoubleWell {
	double v0 = 6., D = 1., kT = 1.;

	double V(double x) const { return v0 * (x * x - 1.) * (x * x - 1.); }
	double dV(double x) const { return 4. * v0 * x * (x * x - 1.); }
	/// Exact probability of each bin [edges[i], edges[i+1]) (quadrature, normalised on the full line).
	Vec p_bins(const Vec &edges) const;
	/// Kramers (overdamped) one-way rate sqrt(V''(a) |V''(b)|) / (2 pi gamma) exp(-dV / kT), gamma = kT / D.
	double kramers_rate() const;
	/// Mean first-passage time from x0 to x_target (> x0) with a reflecting wall at `lo`.
	double mfpt(double x0, double x_target, double lo = -3., int n = 40001) const;
	/// Probability to reach lam_b before lam_a from x.
	double committor_ab(double x, double lam_a, double lam_b) const;
};

enum class Kernel { PER_MOVE, BLOCK_FILTER };
enum class SwapRule { CORRECT, ALWAYS, SIGN_FLIP, HALF };

/// Per-move biased Metropolis in one harmonic window; returns x(block, chain).
Matrix metropolis_window(const DoubleWell &w, double center, double kappa, double x0, size_t n_blocks, size_t steps_per_block, unsigned long long seed, double step = 0.25, size_t n_chains = 1);
/// Block accept/reject filter on the unbiased kernel; `block_acceptance` (optional) receives the acceptance rate.
Matrix block_filter_window(const DoubleWell &w, double center, double kappa, double x0, size_t n_blocks, size_t steps_per_block, unsigned long long seed, double step = 0.25, size_t n_chains = 1, double *block_acceptance = nullptr);
/// Replica exchange between harmonic windows; returns the log (pre-swap coordinates, post-swap assignment).
ExchangeLog window_exchange(const DoubleWell &w, const Vec &centers, double kappa, size_t n_blocks, size_t steps_per_block, unsigned long long seed, Kernel kernel = Kernel::PER_MOVE, SwapRule rule = SwapRule::CORRECT, double x0 = -1., double step = 0.25, int parity_start = 0, Vec *swap_acceptance = nullptr);

/// Reversible birth-death chain with stationary distribution exp(bias) (flat if empty); Metropolis rates keep detailed balance.
void birth_death_chain(size_t n_states, double rate, const Vec &bias, Matrix &T, Vec &pi);
/// Random reversible chain (symmetric weights, ring-connected so that it contains cycles).
void random_reversible_chain(size_t n_states, unsigned long long seed, Matrix &T, Vec &pi, double sparsity = 0.5);
DTraj simulate_chain(const Matrix &T, size_t n_steps, unsigned long long seed, int x0 = 0);
/// Observed two-state process built from four hidden states with slow traps: its Chapman-Kolmogorov test must fail at lag 1.
DTraj lumped_non_markov_chain(size_t n_steps, unsigned long long seed, double eps = 0.10, double to_trap = 0.30, double trap_exit = 0.02);

/// Stationary AR(1) series with unit innovations (true integrated autocorrelation time (1 + phi) / (1 - phi)).
Vec ar1_series(size_t n, double phi, unsigned long long seed, size_t burn = 200);

}

#endif
