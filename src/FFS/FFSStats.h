/**
 * @file    FFSStats.h
 *
 * Estimators of the FFS tool: flux with jackknife and renewal errors, stage probabilities with a binomial error and a
 * bootstrap over the starting configurations, rate with first-order error propagation, combination of independent
 * replicas, and the committor homogeneity test. This is a port of the estimator functions of utils/ffs/ffs_core.py; the
 * returned Json objects use the same keys as the Python dictionaries so that reports can be compared directly.
 * The bootstrap and the Monte-Carlo p-value use their own random numbers (std::mt19937_64), so they agree with the
 * Python values statistically, not digit by digit.
 */
#ifndef FFSSTATS_H_
#define FFSSTATS_H_

#include "FFSJson.h"

#include <vector>

namespace oxffs {

/**
 * walker_records: one list of records per walker (types "start", "cycle", "tail").
 *  flux          = crossings / counted steps over all walkers
 *  se_walkers    = jackknife over walkers (needs >= 3 walkers)
 *  se_renewal    = batch means over blocks of 10 cycles (delta method), valid if cycles are renewal events
 *  flux_upper95  = 3 / T if no crossing was seen
 */
Json flux_estimate(const std::vector<std::vector<Json> > &walker_records);

/// Crossing configuration handles in the order (walker, cycle); incomplete cycles do not contribute.
std::vector<Json> flux_pool(const std::vector<std::vector<Json> > &walker_records);

/// First record of every trial id t < n_trials, in trial order. Duplicates (two runners of the same stage; identical because the
/// seeds are deterministic) and ids beyond the plan are ignored, as in stage_trials_planned() of utils/ffs/ffs_core.py.
std::vector<Json> stage_trials_planned(const std::vector<Json> &trials, long long n_trials);

/// Handles of the successes in trial order (the pool of the next stage), one per trial id.
std::vector<Json> stage_pool(const std::vector<Json> &trials);

/**
 * P = successes / trials with a binomial error and a bootstrap error over the starting configurations (trials started
 * from the same configuration are correlated). Timeouts count as failures in P and as successes in P_upper.
 */
Json stage_estimate(const std::vector<Json> &trials, size_t n_pool, int n_boot, unsigned long long seed);

/// rate = flux * prod P with relative errors added in quadrature; returns {rate, se} (NaN if an input is not finite).
std::pair<double, double> rate_from_parts(double flux, const std::vector<double> &P, double flux_se, const std::vector<double> &P_se);

/// Mean of independent replica rates with the standard error of the mean, geometric mean, relative and log spread.
Json combine_replicas(const std::vector<double> &rates);

/**
 * Homogeneity test of the committor over configurations of one interface: if the coordinate is adequate p_B is the same
 * for every configuration, so the numbers of B outcomes are binomial with a common p. The statistic is Pearson's
 * chi-square of the per-configuration fractions around the pooled fraction; its null distribution is simulated.
 * `coordinate_sufficient` is false when the p-value is below 0.01.
 */
Json committor_analysis(const std::vector<Json> &shots, int n_mc, unsigned long long seed, int min_shots);

}

#endif /* FFSSTATS_H_ */
