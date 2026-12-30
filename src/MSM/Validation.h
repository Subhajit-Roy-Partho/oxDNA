/**
 * @file Validation.h
 *
 * Validation of Markov state models (port of utils/enh_msm/validation.py):
 *  - implied timescales versus lag with a bootstrap over trajectories (multi-threaded)
 *  - Chapman-Kolmogorov test with a bootstrap of the difference prediction - estimate
 *  - metastable sets from the slowest eigenvector
 *  - detection of stuck / unconnected trajectory sets
 * All bootstraps resample whole trajectories (the independent units of a many-short-runs data set)
 * and use one random generator per replicate, so results do not depend on the number of threads.
 */
#ifndef MSM_VALIDATION_H_
#define MSM_VALIDATION_H_

#include "Markov.h"

#include <string>
#include <vector>

namespace msm {

/// numpy-style percentile (linear interpolation) of the finite values; NaN if none
double percentile(std::vector<double> values, double q);

/// n_traj indices drawn with replacement; replicate b of a bootstrap with the given seed
std::vector<int> bootstrap_indices(int n_traj, unsigned long long seed, int replicate);
DTrajSet resample(const DTrajSet &trajs, const std::vector<int> &idx);

struct ImpliedTimescales {
	std::vector<int> lags;
	int k = 0;
	std::vector<std::vector<double>> its, se, lo, hi;  ///< [lag][i]
	std::vector<std::vector<double>> eigenvalues;      ///< [lag][0..k]
	std::vector<double> active_fraction;
	std::vector<int> n_valid;
};

ImpliedTimescales implied_timescales(const DTrajSet &trajs, const std::vector<int> &lags, int k, int n_boot, double dt,
		unsigned long long seed, int n_threads, bool sliding = true);

/// Is timescale i flat for all lags >= lag_min? Within max(rtol * median, z * se) of the median.
bool its_flatness(const ImpliedTimescales &r, int i, int lag_min, double rtol, double z, double *max_rel_dev = nullptr);

/// two sets (sign of the second right eigenvector), ordered by decreasing stationary weight; n_sets = 2 only
std::vector<std::vector<int>> metastable_sets(const MSM &m);

struct CKResult {
	bool passed = false;
	int k_max = 0;
	int lag = 0;
	std::vector<std::vector<double>> pred, est, diff, sd;  ///< [set][k-1]
	std::vector<std::vector<char>> ok;
	int n_boot_valid = 0;
	std::vector<int> active_set;
};

/**
 * Chapman-Kolmogorov test T(k tau) = T(tau)^k on coarse sets (given as lists of ORIGINAL state labels).
 * For set A, p0 = pi restricted to A; P(A at k tau) is predicted by the lag-tau model and estimated by a
 * model at lag k tau. A (set, k) passes if |pred - est| <= z * sd(bootstrap of pred - est) + atol.
 */
CKResult chapman_kolmogorov(const DTrajSet &trajs, int lag, const std::vector<std::vector<int>> &sets, int k_max, int n_boot,
		double dt, unsigned long long seed, double z, double atol, int n_threads, bool sliding = true);

struct StuckFlag {
	std::string code;
	std::string severity;  ///< "error" or "warn"
	std::string message;
};

/** A = states with value >= a_min, B = states with value <= b_max, both inclusive up to rounding: a cluster whose
 * members all sit on the threshold (integer features) has a centre that is off by a few ulp after scaling. */
void threshold_sets(const std::vector<double> &values, double a_min, double b_max, std::vector<int> &a, std::vector<int> &b);

/** First-passage intervals between the hysteresis states A (value >= a_min) and B (value <= b_max). The mean of the
 * completed intervals is biased low when intervals are censored by the end of a run; time_x / (number of exits from x)
 * is the censoring-corrected mean residence time. Results accumulate over successive calls (one call per run). */
struct HysteresisTimes {
	std::vector<double> a_to_b, b_to_a;
	double time_a = 0., time_b = 0.;
};
void hysteresis_times(const std::vector<double> &v, double a_min, double b_max, double dt, HysteresisTimes &h);

struct StuckReport {
	std::vector<StuckFlag> flags;
	std::vector<std::vector<long long>> set_transitions;  ///< non-overlapping windows at the lag
	double frozen_fraction = 0.;
	double mixing_fraction = 0.;
	bool ok() const;
	bool has(const std::string &code) const;
};

/**
 * Flag data that cannot support an equilibrium MSM: several well-populated communicating classes
 * (disconnected), an unvisited set, fewer than min_crossings set-to-set transitions in either direction,
 * frozen trajectories. Warnings: slowest implied timescale longer than the longest trajectory,
 * sparse states, small active set. Mirrors stuck_report() of the Python reference.
 */
StuckReport stuck_report(const DTrajSet &trajs, int lag, const std::vector<std::vector<int>> &sets, double dt, int min_crossings = 10,
		double min_component_fraction = 0.05, double max_frozen_fraction = 0.5, int min_state_counts = 10);

}

#endif /* MSM_VALIDATION_H_ */
