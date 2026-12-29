/**
 * @file KMeans.h
 *
 * k-means discretisation of feature trajectories (port of utils/enh_msm/discretize.py).
 * Features are divided by their standard deviation (or by user-given scales) so that columns with
 * different units are comparable. Seeding is k-means++; Lloyd iterations are multi-threaded over
 * blocks of frames. Empty clusters are re-seeded at the worst-fitted point.
 */
#ifndef MSM_KMEANS_H_
#define MSM_KMEANS_H_

#include "Markov.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace msm {

/// Feature trajectories: trajs[i] holds n_i frames of `dim` numbers, row-major.
struct FeatureSet {
	int dim = 0;
	std::vector<std::vector<double>> trajs;

	size_t n_frames() const;
	size_t n_frames(int traj) const { return dim ? trajs[traj].size() / dim : 0; }
};

class KMeansDiscretizer {
public:
	/**
	 * @param n_clusters requested number of states (clipped to the number of distinct frames)
	 * @param scale per-column divisors; empty = standard deviation of the fit data; all ones = raw features
	 */
	KMeansDiscretizer(int n_clusters, unsigned long long seed, int n_threads, std::vector<double> scale = {}, int n_init = 3,
			size_t max_points = 50000);

	void fit(const FeatureSet &features);
	/// labels of every frame, one vector per trajectory
	std::vector<DTraj> assign(const FeatureSet &features) const;
	int assign_frame(const double *x) const;

	int n_states() const { return (int) _centers.size() / std::max(_dim, 1); }
	int dim() const { return _dim; }
	/// centre k in the ORIGINAL feature units
	std::vector<double> center(int k) const;
	const std::vector<double> &scale() const { return _scale; }
	double inertia() const { return _inertia; }

private:
	int _n_clusters;
	unsigned long long _seed;
	int _n_threads;
	int _n_init;
	size_t _max_points;
	int _dim = 0;
	std::vector<double> _scale;
	std::vector<double> _centers;  // scaled units, n_states x dim
	double _inertia = 0.;

	/// nearest centre of n frames; scale = nullptr means the frames are already scaled
	void assign_block(const double *x, size_t n, int *labels, double *dist2, const double *scale) const;
};

}

#endif /* MSM_KMEANS_H_ */
