/*
 * timeseries.cpp - see timeseries.h. Every function follows the Python reference line by line so that results can be
 * compared number by number (test/Diag/test_diag.cpp and test/Diag/compare_python.py).
 */
#include "timeseries.h"

#include <algorithm>
#include <cmath>

namespace oxdiag {

static const double RELIABLE_FACTOR = 50.;
static const double KS_CRIT_95 = 1.358;
static const size_t DIRECT_LAGS = 256; // see tau_int

// ---------------------------------------------------------------- tau_int and ESS
TauResult tau_int(const Vec &x, double c, int *level_hint) {
	// level 0: direct summation first; 1: FFT up to n/3 lags first; 2: full FFT straight away (hint of a previous call)
	const int start_level = level_hint ? *level_hint : 0;
	int level_used = 0;
	TauResult r;
	const size_t n = x.size();
	r.n = n;
	if(n < 3) {
		r.tau = (double) std::max<size_t>(n, 1);
		r.constant = true;
		return r;
	}
	double lo = x[0], hi = x[0];
	bool finite = true;
	for(size_t i = 0; i < n; i++) {
		lo = std::min(lo, x[i]);
		hi = std::max(hi, x[i]);
		finite = finite && std::isfinite(x[i]);
	}
	if(hi == lo || !finite) {
		r.tau = (double) n;
		r.window = n - 1;
		r.constant = true;
		return r;
	}
	// Typical windows are a few tens of lags, so the autocovariance is first summed directly lag by lag (O(n M));
	// only if the Sokal rule is not met within DIRECT_LAGS lags the full FFT autocorrelation is used.  Both paths
	// compute the same biased estimator, so the result does not depend on the path taken.
	double tau = 1.;
	size_t w = n - 1;
	bool found = false;
	double last = 0.;
	{
		const double mu = mean(x);
		Vec d(n);
		for(size_t i = 0; i < n; i++) {
			d[i] = x[i] - mu;
		}
		double c0 = 0.;
		for(size_t i = 0; i < n; i++) {
			c0 += d[i] * d[i];
		}
		const size_t max_direct = start_level >= 1 ? 0 : std::min<size_t>(n - 1, DIRECT_LAGS);
		double running = 1.; // rho(0)
		for(size_t m = 0; m <= max_direct && !found; m++) {
			if(m > 0) {
				double cm = 0.;
				for(size_t i = 0; i + m < n; i++) {
					cm += d[i] * d[i + m];
				}
				running += cm / c0;
			}
			last = 2. * running - 1.;
			if((double) m >= c * last) {
				w = m;
				tau = last;
				found = true;
			}
		}
		if(!found && max_direct < n - 1) {
			// FFT autocorrelation, first only up to n/3 lags (about half the work), then, if the window is still not
			// found, all lags.  Both give the same numbers for the lags they share.
			const size_t lag_limits[2] = {n / 3, n - 1};
			for(int pass = start_level >= 2 ? 1 : 0; pass < 2 && !found; pass++) {
				level_used = pass + 1;
				const Vec rho = autocorrelation(x, lag_limits[pass]);
				double run = rho[0];
				for(size_t m = 0; m < rho.size(); m++) {
					if(m > 0) {
						run += rho[m];
					}
					last = 2. * run - 1.;
					if((double) m >= c * last) {
						w = m;
						tau = last;
						found = true;
						break;
					}
				}
			}
		}
		if(!found) {
			tau = last;
		}
	}
	if(level_hint) {
		*level_hint = std::max(*level_hint, level_used);
	}
	r.tau = std::max(tau, 1.);
	r.window = w;
	r.window_found = found;
	r.reliable = found && (double) n >= RELIABLE_FACTOR * r.tau;
	return r;
}

size_t thin_stride(double tau) {
	return std::max<size_t>(1, (size_t) std::ceil(2. * tau));
}

double sem_ess(const Vec &x, double c) {
	const TauResult t = tau_int(x, c);
	if(t.constant) {
		return 0.;
	}
	return std::sqrt(variance(x, 1) / t.ess());
}

// ---------------------------------------------------------------- block averaging
BlockResult block_average(const Vec &x, int min_blocks, double rel_tol, double noise_sigmas) {
	BlockResult res;
	Vec cur = x;
	size_t size = 1;
	while(cur.size() >= 4) {
		const size_t nb = cur.size();
		// quirk kept from the reference: sqrt(var / (nb - 1)) with the ddof = 1 variance
		res.sem.push_back(nb > 1 ? std::sqrt(variance(cur, 1) / (double) (nb - 1)) : NAN);
		res.block_size.push_back(size);
		res.n_blocks.push_back(nb);
		if(nb % 2) {
			cur.pop_back();
		}
		Vec next(cur.size() / 2);
		for(size_t i = 0; i < next.size(); i++) {
			next[i] = 0.5 * (cur[2 * i] + cur[2 * i + 1]);
		}
		cur.swap(next);
		size *= 2;
	}
	std::vector<size_t> usable;
	for(size_t i = 0; i < res.n_blocks.size(); i++) {
		if(res.n_blocks[i] >= (size_t) min_blocks) {
			usable.push_back(i);
		}
	}
	res.usable_levels = (int) usable.size();
	res.naive_sem = res.sem.empty() ? NAN : res.sem[0];
	if(usable.size() < 3 || res.naive_sem == 0. || !std::isfinite(res.naive_sem)) {
		if(res.naive_sem == 0.) { // constant series: nothing to average
			res.sem_plateau = 0.;
			res.spread = 0.;
			res.has_plateau_value = true;
		}
		return res;
	}
	double smin = INFINITY, smax = -INFINITY, ssum = 0.;
	for(size_t k = usable.size() - 3; k < usable.size(); k++) {
		const double s = res.sem[usable[k]];
		smin = std::min(smin, s);
		smax = std::max(smax, s);
		ssum += s;
	}
	const double mean_s = ssum / 3.;
	res.spread = (smax - smin) / mean_s;
	const size_t nb_last = res.n_blocks[usable.back()];
	res.tolerance = rel_tol + noise_sigmas / std::sqrt(2. * ((double) nb_last - 1.));
	res.sem_plateau = mean_s;
	res.has_plateau_value = true;
	res.plateau = res.spread <= res.tolerance && mean_s >= (1. - res.tolerance) * res.naive_sem;
	return res;
}

// ---------------------------------------------------------------- Chodera equilibration detection
EquilResult detect_equilibration(const Vec &x, int n_candidates, double max_frac, double c) {
	EquilResult r;
	const size_t n = x.size();
	if(n < 10) {
		r.g = (double) n;
		return r;
	}
	// candidate grid = unique(linspace(0, int(max_frac n), n_candidates).astype(int)), as numpy does
	const double top = (double) (long) (max_frac * (double) n);
	std::vector<size_t> cand;
	for(int i = 0; i < n_candidates; i++) {
		const double v = (i == n_candidates - 1) ? top : (double) i * (top / (double) (n_candidates - 1));
		const size_t t = (size_t) v;
		if(cand.empty() || t != cand.back()) {
			cand.push_back(t);
		}
	}
	double best = -INFINITY;
	int level = 0;
	size_t best_i = 0;
	double best_g = 1.;
	for(size_t i = 0; i < cand.size(); i++) {
		const Vec tail(x.begin() + cand[i], x.end());
		// a long window at one t0 means the cheaper methods will fail again at the next: the hint remembers the level
		const TauResult t = tau_int(tail, c, &level);
		const double neff = (double) (n - cand[i]) / t.tau;
		if(neff > best) { // strict: ties keep the smaller t0
			best = neff;
			best_i = i;
			best_g = t.tau;
		}
	}
	r.t0 = cand[best_i];
	r.g = best_g;
	r.neff = best;
	r.at_limit = cand[best_i] >= 0.95 * (double) cand.back() && cand.back() > 0;
	return r;
}

// ---------------------------------------------------------------- R-hat
static double rhat_classic(const std::vector<Vec> &chains) {
	const size_t m = chains.size();
	const size_t n = chains.empty() ? 0 : chains[0].size();
	if(m < 2 || n < 2) {
		return NAN;
	}
	double w = 0.;
	Vec means(m);
	for(size_t i = 0; i < m; i++) {
		w += variance(chains[i], 1);
		means[i] = mean(chains[i]);
	}
	w /= (double) m;
	const double b = (double) n * variance(means, 1);
	if(w == 0.) {
		return b > 0. ? INFINITY : 1.;
	}
	const double var_plus = ((double) n - 1.) / (double) n * w + b / (double) n;
	return std::sqrt(var_plus / w);
}

/// Pooled rank transform followed by the inverse normal CDF (Vehtari et al. 2021), shape preserved.
static std::vector<Vec> rank_normalise(const std::vector<Vec> &chains) {
	Vec flat;
	for(size_t i = 0; i < chains.size(); i++) {
		flat.insert(flat.end(), chains[i].begin(), chains[i].end());
	}
	const Vec r = rank_average(flat);
	std::vector<Vec> out(chains.size());
	size_t k = 0;
	for(size_t i = 0; i < chains.size(); i++) {
		out[i].resize(chains[i].size());
		for(size_t j = 0; j < chains[i].size(); j++, k++) {
			out[i][j] = normal_quantile((r[k] - 0.375) / ((double) flat.size() + 0.25));
		}
	}
	return out;
}

RhatResult split_rhat(const std::vector<Vec> &chains) {
	RhatResult res;
	size_t n = chains.empty() ? 0 : chains[0].size();
	for(size_t i = 0; i < chains.size(); i++) {
		n = std::min(n, chains[i].size());
	}
	const size_t half = n / 2;
	if(half < 2) {
		return res;
	}
	std::vector<Vec> parts;
	Vec all;
	for(size_t i = 0; i < chains.size(); i++) {
		const size_t off = chains[i].size() - n;
		parts.push_back(Vec(chains[i].begin() + off, chains[i].begin() + off + half));
		parts.push_back(Vec(chains[i].begin() + off + half, chains[i].begin() + off + 2 * half));
	}
	for(size_t i = 0; i < parts.size(); i++) {
		all.insert(all.end(), parts[i].begin(), parts[i].end());
	}
	res.classic = rhat_classic(parts);
	res.bulk = rhat_classic(rank_normalise(parts));
	const double med = median(all);
	std::vector<Vec> folded(parts.size());
	for(size_t i = 0; i < parts.size(); i++) {
		folded[i].resize(parts[i].size());
		for(size_t j = 0; j < parts[i].size(); j++) {
			folded[i][j] = std::fabs(parts[i][j] - med);
		}
	}
	res.folded = rhat_classic(rank_normalise(folded));
	if(std::isnan(res.bulk)) {
		res.rhat = res.folded;
	}
	else if(std::isnan(res.folded)) {
		res.rhat = res.bulk;
	}
	else {
		res.rhat = std::max(res.bulk, res.folded);
	}
	return res;
}

// ---------------------------------------------------------------- KS, JSD
double ks_distance(const Vec &a_in, const Vec &b_in) {
	Vec a = a_in, b = b_in;
	std::sort(a.begin(), a.end());
	std::sort(b.begin(), b.end());
	size_t i = 0, j = 0;
	double d = 0.;
	while(i < a.size() || j < b.size()) {
		const double v = (j >= b.size() || (i < a.size() && a[i] <= b[j])) ? a[i] : b[j];
		while(i < a.size() && a[i] <= v) {
			i++;
		}
		while(j < b.size() && b[j] <= v) {
			j++;
		}
		d = std::max(d, std::fabs((double) i / (double) a.size() - (double) j / (double) b.size()));
	}
	return d;
}

static Vec histogram_counts(const Vec &x, double lo, double hi, int bins) {
	Vec h(bins, 0.);
	const double width = (hi - lo) / bins;
	for(size_t i = 0; i < x.size(); i++) {
		int k = (int) std::floor((x[i] - lo) / width);
		// numpy.histogram: the last bin is closed on the right
		k = std::min(std::max(k, 0), bins - 1);
		h[k] += 1.;
	}
	return h;
}

double jsd(const Vec &a, const Vec &b, int bins) {
	double lo = INFINITY, hi = -INFINITY;
	for(size_t i = 0; i < a.size(); i++) {
		lo = std::min(lo, a[i]);
		hi = std::max(hi, a[i]);
	}
	for(size_t i = 0; i < b.size(); i++) {
		lo = std::min(lo, b[i]);
		hi = std::max(hi, b[i]);
	}
	if(lo == hi) {
		return 0.;
	}
	Vec pa = histogram_counts(a, lo, hi, bins), pb = histogram_counts(b, lo, hi, bins);
	double sa = 0., sb = 0.;
	for(int i = 0; i < bins; i++) {
		sa += pa[i];
		sb += pb[i];
	}
	double out = 0.;
	for(int i = 0; i < bins; i++) {
		pa[i] /= sa;
		pb[i] /= sb;
		const double m = 0.5 * (pa[i] + pb[i]);
		if(pa[i] > 0.) {
			out += 0.5 * pa[i] * std::log2(pa[i] / m);
		}
		if(pb[i] > 0.) {
			out += 0.5 * pb[i] * std::log2(pb[i] / m);
		}
	}
	return out;
}

// ---------------------------------------------------------------- two-sided and drift tests
/// Pooled mean (weighted by length), SEM from per-chain ESS, and summed ESS of a group of chains.
static void group_mean_sem(const std::vector<Vec> &chains, double &mean_out, double &sem_out, double &ess_out) {
	double n_tot = 0., wsum = 0., var = 0., ess_sum = 0.;
	for(size_t i = 0; i < chains.size(); i++) {
		const TauResult t = tau_int(chains[i]);
		const double n = (double) chains[i].size();
		const double v = t.constant ? 0. : variance(chains[i], 1) / t.ess();
		n_tot += n;
		wsum += n * mean(chains[i]);
		var += n * n * v;
		ess_sum += t.ess();
	}
	mean_out = wsum / n_tot;
	sem_out = std::sqrt(var / (n_tot * n_tot));
	ess_out = ess_sum;
}

TwoSidedResult two_sided_test(const std::vector<Vec> &side_a, const std::vector<Vec> &side_b, double z_max, double ks_max, double rhat_max) {
	TwoSidedResult r;
	group_mean_sem(side_a, r.mean_a, r.sem_a, r.ess_a);
	group_mean_sem(side_b, r.mean_b, r.sem_b, r.ess_b);
	const double den = std::hypot(r.sem_a, r.sem_b);
	r.z = den == 0. ? (r.mean_a == r.mean_b ? 0. : INFINITY) : std::fabs(r.mean_a - r.mean_b) / den;
	Vec pa, pb;
	for(size_t i = 0; i < side_a.size(); i++) {
		pa.insert(pa.end(), side_a[i].begin(), side_a[i].end());
	}
	for(size_t i = 0; i < side_b.size(); i++) {
		pb.insert(pb.end(), side_b[i].begin(), side_b[i].end());
	}
	r.ks = ks_distance(pa, pb);
	const double n1 = std::max(r.ess_a, 1.), n2 = std::max(r.ess_b, 1.);
	r.ks_noise95 = KS_CRIT_95 * std::sqrt((n1 + n2) / (n1 * n2));
	r.jsd = jsd(pa, pb);
	std::vector<Vec> all = side_a;
	all.insert(all.end(), side_b.begin(), side_b.end());
	const RhatResult rh = split_rhat(all);
	r.rhat = rh.rhat;
	r.rhat_classic = rh.classic;
	r.z_ok = r.z <= z_max;
	r.ks_ok = r.ks <= ks_max;
	r.rhat_ok = r.rhat <= rhat_max;
	r.agree = r.z_ok && r.ks_ok;
	return r;
}

DriftResult drift_test(const Vec &x, double z_max, double c) {
	DriftResult r;
	const size_t h = x.size() / 2;
	const Vec a(x.begin(), x.begin() + h), b(x.begin() + h, x.begin() + 2 * h);
	r.mean_first = mean(a);
	r.mean_second = mean(b);
	r.sem_first = sem_ess(a, c);
	r.sem_second = sem_ess(b, c);
	const double den = std::hypot(r.sem_first, r.sem_second);
	r.drift_z = den == 0. ? (r.mean_first == r.mean_second ? 0. : INFINITY) : std::fabs(r.mean_second - r.mean_first) / den;
	r.ok = r.drift_z <= z_max;
	r.sd = x.size() > 1 ? std::sqrt(variance(x, 1)) : 0.;
	return r;
}

}
