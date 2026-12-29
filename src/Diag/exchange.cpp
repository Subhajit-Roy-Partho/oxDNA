/*
 * exchange.cpp - see exchange.h.
 */
#include "exchange.h"

#include <algorithm>
#include <cmath>

namespace oxdiag {

bool ExchangeLog::accepted(size_t b, size_t k) const {
	if(!attempted(b, k)) {
		return false;
	}
	// the two replicas were exchanged: each now sits where the other was
	return a(b, k) == pre(b, k + 1) && a(b, k + 1) == pre(b, k) && a(b, k) != pre(b, k);
}

Matrix ExchangeLog::replica_series() const {
	Matrix out(n_blocks, n_windows);
	for(size_t b = 0; b < n_blocks; b++) {
		for(size_t w = 0; w < n_windows; w++) {
			out(b, (size_t) pre(b, w)) = x(b, w);
		}
	}
	return out;
}

std::vector<int> ExchangeLog::replica_window_path() const {
	std::vector<int> out(n_blocks * n_windows);
	for(size_t b = 0; b < n_blocks; b++) {
		for(size_t w = 0; w < n_windows; w++) {
			out[b * n_windows + (size_t) a(b, w)] = (int) w;
		}
	}
	return out;
}

SwapAcceptance swap_acceptance(const ExchangeLog &log, size_t burn) {
	SwapAcceptance r;
	const size_t npairs = log.n_windows - 1;
	r.per_pair.assign(npairs, NAN);
	r.n_attempts.assign(npairs, 0);
	Vec good;
	for(size_t k = 0; k < npairs; k++) {
		size_t att = 0, acc = 0;
		for(size_t b = burn; b < log.n_blocks; b++) {
			if(log.attempted(b, k)) {
				att++;
				acc += log.accepted(b, k);
			}
		}
		r.n_attempts[k] = att;
		if(att > 0) {
			r.per_pair[k] = (double) acc / (double) att;
			good.push_back(r.per_pair[k]);
		}
		else {
			r.n_pairs_without_trials++;
		}
	}
	if(!good.empty()) {
		r.median = median(good);
		r.min = *std::min_element(good.begin(), good.end());
	}
	return r;
}

int count_round_trips(const Vec &series, double lo, double hi, size_t burn) {
	int state = 0, trips = 0; // 0: waiting for lo, 1: at lo (armed), 2: seen hi after lo
	for(size_t i = burn; i < series.size(); i++) {
		const double v = series[i];
		if(v <= lo) {
			if(state == 2) {
				trips++;
			}
			state = 1;
		}
		else if(v >= hi && state == 1) {
			state = 2;
		}
	}
	return trips;
}

int count_traversals(const Vec &series, double lo, double hi, size_t burn) {
	int last = 0, n = 0;
	for(size_t i = burn; i < series.size(); i++) {
		const double v = series[i];
		if(v <= lo) {
			if(last == 2) {
				n++;
			}
			last = 1;
		}
		else if(v >= hi) {
			if(last == 1) {
				n++;
			}
			last = 2;
		}
	}
	return n;
}

static void summarise(RoundTrips &r) {
	Vec t(r.per_replica.begin(), r.per_replica.end());
	r.median = median(t);
	r.min = *std::min_element(r.per_replica.begin(), r.per_replica.end());
	r.max = *std::max_element(r.per_replica.begin(), r.per_replica.end());
	r.total = 0;
	for(size_t i = 0; i < r.per_replica.size(); i++) {
		r.total += r.per_replica[i];
	}
}

RoundTrips round_trips_coordinate(const ExchangeLog &log, double lo, double hi, size_t burn) {
	RoundTrips r;
	const Matrix qr = log.replica_series();
	r.max_coordinate = -INFINITY;
	r.min_coordinate = INFINITY;
	for(size_t rep = 0; rep < log.n_windows; rep++) {
		Vec s(log.n_blocks);
		double mn = INFINITY, mx = -INFINITY;
		for(size_t b = 0; b < log.n_blocks; b++) {
			s[b] = qr(b, rep);
			if(b >= burn) {
				mn = std::min(mn, s[b]);
				mx = std::max(mx, s[b]);
			}
		}
		r.per_replica.push_back(count_round_trips(s, lo, hi, burn));
		r.traversals_total += count_traversals(s, lo, hi, burn);
		r.replicas_visiting_both += (mn <= lo && mx >= hi);
		r.max_coordinate = std::max(r.max_coordinate, mx);
		r.min_coordinate = std::min(r.min_coordinate, mn);
	}
	summarise(r);
	return r;
}

RoundTrips round_trips_label(const ExchangeLog &log, size_t burn) {
	RoundTrips r;
	const std::vector<int> path = log.replica_window_path();
	const double top = (double) log.n_windows - 1.;
	for(size_t rep = 0; rep < log.n_windows; rep++) {
		Vec s(log.n_blocks);
		for(size_t b = 0; b < log.n_blocks; b++) {
			s[b] = path[b * log.n_windows + rep];
		}
		r.per_replica.push_back(count_round_trips(s, 0., top, burn));
		r.traversals_total += count_traversals(s, 0., top, burn);
	}
	summarise(r);
	return r;
}

BiasFunction harmonic_bias_function(const Vec &centers, const Vec &kappas) {
	return [centers, kappas](int k, double x) {
		const double kap = kappas.size() == 1 ? kappas[0] : kappas[(size_t) k];
		return 0.5 * kap * (x - centers[(size_t) k]) * (x - centers[(size_t) k]);
	};
}

SwapRuleCheck swap_rule_check(const ExchangeLog &log, const BiasFunction &u, size_t burn, double z_max, double rel_max) {
	SwapRuleCheck r;
	double pooled_obs = 0., pooled_pred = 0., pooled_var = 0.;
	Vec all_p, all_o;
	const double inf = INFINITY;
	for(size_t k = 0; k + 1 < log.n_windows; k++) {
		double obs = 0., pred = 0., var = 0.;
		size_t n = 0;
		for(size_t b = burn; b < log.n_blocks; b++) {
			if(!log.attempted(b, k)) {
				continue;
			}
			const double xa = log.x(b, k), xb = log.x(b, k + 1);
			const double lr = -(u((int) k, xb) + u((int) k + 1, xa)) + (u((int) k, xa) + u((int) k + 1, xb));
			const double p = std::min(1., std::exp(std::min(lr, 0.)));
			const double o = log.accepted(b, k) ? 1. : 0.;
			all_p.push_back(p);
			all_o.push_back(o);
			obs += o;
			pred += p;
			var += p * (1. - p);
			n++;
		}
		if(n == 0) {
			continue;
		}
		const double diff = obs - pred;
		const double z = var > 0. ? diff / std::sqrt(var) : (std::fabs(diff) < 1e-9 ? 0. : std::copysign(inf, diff));
		r.worst_pair_abs_z = std::max(r.worst_pair_abs_z, std::fabs(z));
		pooled_obs += obs;
		pooled_pred += pred;
		pooled_var += var;
		r.n_trials += n;
	}
	const double diff = pooled_obs - pooled_pred;
	r.z = pooled_var > 0. ? diff / std::sqrt(pooled_var) : (std::fabs(diff) < 1e-9 ? 0. : std::copysign(inf, diff));
	const double nt = (double) std::max<size_t>(r.n_trials, 1);
	r.observed = pooled_obs / nt;
	r.predicted = pooled_pred / nt;
	r.relative_gap = std::fabs(r.observed - r.predicted) / std::max(r.predicted, 1e-12);
	// reliability by predicted probability: a rule can match in aggregate and still be wrong conditionally
	const double edges[6] = {0., 0.1, 0.3, 0.6, 0.9, 1. + 1e-12};
	for(int bin = 0; bin < 5; bin++) {
		double o = 0., p = 0., v = 0.;
		size_t n = 0;
		for(size_t i = 0; i < all_p.size(); i++) {
			if(all_p[i] >= edges[bin] && all_p[i] < edges[bin + 1]) {
				o += all_o[i];
				p += all_p[i];
				v += all_p[i] * (1. - all_p[i]);
				n++;
			}
		}
		if(n >= 100 && v > 0.) {
			r.worst_bin_abs_z = std::max(r.worst_bin_abs_z, std::fabs((o - p) / std::sqrt(v)));
		}
	}
	const bool wrong = std::fabs(r.z) > z_max || (r.worst_pair_abs_z > z_max && r.relative_gap > rel_max) || r.worst_bin_abs_z > 2. * z_max;
	r.rule_ok = !wrong;
	return r;
}

}
