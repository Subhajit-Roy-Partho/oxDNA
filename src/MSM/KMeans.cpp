/**
 * @file KMeans.cpp
 *
 * Lloyd's algorithm on scaled features. The frame set is split into blocks; every thread computes
 * the nearest centre of its block and its partial sums, which are then reduced. This is the
 * dominant cost of the adaptive loop (k-means is refitted every round), hence the threading.
 */
#include "KMeans.h"

#include "Parallel.h"
#include "../Utilities/oxDNAException.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

namespace msm {

size_t FeatureSet::n_frames() const {
	size_t n = 0;
	for(const auto &t : trajs) {
		n += dim ? t.size() / dim : 0;
	}
	return n;
}

KMeansDiscretizer::KMeansDiscretizer(int n_clusters, unsigned long long seed, int n_threads, std::vector<double> scale, int n_init,
		size_t max_points) :
				_n_clusters(n_clusters),
				_seed(seed),
				_n_threads(std::max(1, n_threads)),
				_n_init(n_init),
				_max_points(max_points),
				_scale(scale) {
}

void KMeansDiscretizer::assign_block(const double *x, size_t n, int *labels, double *dist2, const double *scale) const {
	const int k = n_states();
	for(size_t i = 0; i < n; i++) {
		const double *p = x + i * _dim;
		double best = std::numeric_limits<double>::max();
		int arg = 0;
		for(int c = 0; c < k; c++) {
			const double *q = &_centers[(size_t) c * _dim];
			double d = 0.;
			for(int j = 0; j < _dim; j++) {
				double diff = (scale ? p[j] / scale[j] : p[j]) - q[j];
				d += diff * diff;
			}
			if(d < best) {
				best = d;
				arg = c;
			}
		}
		labels[i] = arg;
		if(dist2) {
			dist2[i] = best;
		}
	}
}

void KMeansDiscretizer::fit(const FeatureSet &features) {
	_dim = features.dim;
	const size_t total = features.n_frames();
	if(total == 0) {
		throw oxDNAException("KMeansDiscretizer: no frames to fit");
	}
	// stack all frames
	std::vector<double> all;
	all.reserve(total * _dim);
	for(const auto &t : features.trajs) {
		all.insert(all.end(), t.begin(), t.end());
	}
	if(_scale.empty()) {
		_scale.assign(_dim, 1.);
		for(int j = 0; j < _dim; j++) {
			double m = 0., s = 0.;
			for(size_t i = 0; i < total; i++) m += all[i * _dim + j];
			m /= total;
			for(size_t i = 0; i < total; i++) s += (all[i * _dim + j] - m) * (all[i * _dim + j] - m);
			s = std::sqrt(s / total);
			_scale[j] = s > 0. ? s : 1.;
		}
	}
	std::mt19937_64 rng(_seed);
	// subsample for the fit
	std::vector<size_t> idx(total);
	std::iota(idx.begin(), idx.end(), 0);
	if(total > _max_points) {
		std::shuffle(idx.begin(), idx.end(), rng);
		idx.resize(_max_points);
		std::sort(idx.begin(), idx.end());
	}
	const size_t n = idx.size();
	std::vector<double> x(n * _dim);
	for(size_t i = 0; i < n; i++) {
		for(int j = 0; j < _dim; j++) x[i * _dim + j] = all[idx[i] * _dim + j] / _scale[j];
	}
	// number of distinct points limits k
	std::vector<size_t> order(n);
	std::iota(order.begin(), order.end(), 0);
	auto less_row = [&](size_t a, size_t b) {
		return std::lexicographical_compare(&x[a * _dim], &x[a * _dim] + _dim, &x[b * _dim], &x[b * _dim] + _dim);
	};
	std::sort(order.begin(), order.end(), less_row);
	size_t distinct = 1;
	for(size_t i = 1; i < n; i++) {
		if(less_row(order[i - 1], order[i])) distinct++;
	}
	const int k = (int) std::min<size_t>(_n_clusters, distinct);

	std::vector<double> best_centers;
	double best_inertia = std::numeric_limits<double>::max();
	std::vector<double> d2(n), dnew(n);
	std::vector<int> lab(n);
	const int nblocks = std::min<int>(_n_threads * 4, (int) std::max<size_t>(1, n / 256));
	auto block_range = [&](int b, size_t &lo, size_t &hi) {
		lo = n * b / nblocks;
		hi = n * (b + 1) / nblocks;
	};

	for(int init = 0; init < _n_init; init++) {
		std::vector<double> c((size_t) k * _dim);
		// k-means++ seeding
		size_t first = std::uniform_int_distribution<size_t>(0, n - 1)(rng);
		std::copy(&x[first * _dim], &x[first * _dim] + _dim, c.begin());
		auto dist_to = [&](size_t i, const double *q) {
			double d = 0.;
			for(int j = 0; j < _dim; j++) d += (x[i * _dim + j] - q[j]) * (x[i * _dim + j] - q[j]);
			return d;
		};
		for(size_t i = 0; i < n; i++) d2[i] = dist_to(i, &c[0]);
		for(int ci = 1; ci < k; ci++) {
			double tot = 0.;
			for(double v : d2) tot += v;
			size_t pick;
			if(tot <= 0.) {
				pick = std::uniform_int_distribution<size_t>(0, n - 1)(rng);
			}
			else {
				double r = std::uniform_real_distribution<double>(0., tot)(rng), acc = 0.;
				pick = n - 1;
				for(size_t i = 0; i < n; i++) {
					acc += d2[i];
					if(acc >= r) {
						pick = i;
						break;
					}
				}
			}
			std::copy(&x[pick * _dim], &x[pick * _dim] + _dim, c.begin() + (size_t) ci * _dim);
			parallel_for(nblocks, _n_threads, [&](int b) {
				size_t lo, hi;
				block_range(b, lo, hi);
				for(size_t i = lo; i < hi; i++) d2[i] = std::min(d2[i], dist_to(i, &c[(size_t) ci * _dim]));
			});
		}

		// Lloyd iterations
		_centers = c;
		double prev = std::numeric_limits<double>::max(), inertia = 0.;
		for(int it = 0; it < 100; it++) {
			std::vector<std::vector<double>> psum(nblocks, std::vector<double>((size_t) k * _dim, 0.));
			std::vector<std::vector<long long>> pcnt(nblocks, std::vector<long long>(k, 0));
			// x is already scaled, so assign with scale = nullptr
			parallel_for(nblocks, _n_threads, [&](int b) {
				size_t lo, hi;
				block_range(b, lo, hi);
				assign_block(&x[lo * _dim], hi - lo, &lab[lo], &d2[lo], nullptr);
				for(size_t i = lo; i < hi; i++) {
					pcnt[b][lab[i]]++;
					for(int j = 0; j < _dim; j++) psum[b][(size_t) lab[i] * _dim + j] += x[i * _dim + j];
				}
			});
			inertia = 0.;
			for(double v : d2) inertia += v;
			std::vector<long long> cnt(k, 0);
			std::vector<double> sum((size_t) k * _dim, 0.);
			for(int b = 0; b < nblocks; b++) {
				for(int ci = 0; ci < k; ci++) cnt[ci] += pcnt[b][ci];
				for(size_t q = 0; q < sum.size(); q++) sum[q] += psum[b][q];
			}
			for(int ci = 0; ci < k; ci++) {
				if(cnt[ci] > 0) {
					for(int j = 0; j < _dim; j++) _centers[(size_t) ci * _dim + j] = sum[(size_t) ci * _dim + j] / cnt[ci];
				}
				else {  // empty cluster: re-seed at the worst-fitted point
					size_t worst = std::max_element(d2.begin(), d2.end()) - d2.begin();
					std::copy(&x[worst * _dim], &x[worst * _dim] + _dim, _centers.begin() + (size_t) ci * _dim);
					d2[worst] = 0.;
				}
			}
			if(prev - inertia <= 1e-6 * std::max(inertia, 1.)) break;
			prev = inertia;
		}
		// final inertia for the converged centres
		parallel_for(nblocks, _n_threads, [&](int b) {
			size_t lo, hi;
			block_range(b, lo, hi);
			assign_block(&x[lo * _dim], hi - lo, &lab[lo], &dnew[lo], nullptr);
		});
		inertia = 0.;
		for(double v : dnew) inertia += v;
		if(inertia < best_inertia) {
			best_inertia = inertia;
			best_centers = _centers;
		}
	}
	_centers = best_centers;
	_inertia = best_inertia;
}

int KMeansDiscretizer::assign_frame(const double *x) const {
	int label;
	assign_block(x, 1, &label, nullptr, _scale.data());
	return label;
}

std::vector<DTraj> KMeansDiscretizer::assign(const FeatureSet &features) const {
	std::vector<DTraj> out(features.trajs.size());
	// threads over trajectories (the usual case: thousands of short ones)
	parallel_for((int) features.trajs.size(), _n_threads, [&](int i) {
		size_t n = features.n_frames(i);
		out[i].resize(n);
		if(n) assign_block(features.trajs[i].data(), n, out[i].data(), nullptr, _scale.data());
	});
	return out;
}

std::vector<double> KMeansDiscretizer::center(int k) const {
	std::vector<double> c(_dim);
	for(int j = 0; j < _dim; j++) c[j] = _centers[(size_t) k * _dim + j] * _scale[j];
	return c;
}

}
