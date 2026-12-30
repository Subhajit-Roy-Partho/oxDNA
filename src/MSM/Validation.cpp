/**
 * @file Validation.cpp
 *
 * See Validation.h. The Chapman-Kolmogorov machinery follows the Python reference exactly:
 * (1) iterate to the set of states that is strongly connected in the count matrices of ALL lags k tau,
 * (2) estimate a reversible MSM at every lag on that common set, (3) compare the lag-tau model
 * propagated k times with the lag-k-tau model, starting from the same distribution.
 */
#include "Validation.h"

#include "Parallel.h"
#include "TPT.h"
#include "../Utilities/oxDNAException.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <sstream>

namespace msm {

double percentile(std::vector<double> v, double q) {
	v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
	if(v.empty()) {
		return std::nan("");
	}
	std::sort(v.begin(), v.end());
	double pos = (q / 100.) * (v.size() - 1);
	size_t lo = (size_t) std::floor(pos);
	size_t hi = std::min(lo + 1, v.size() - 1);
	return v[lo] + (pos - lo) * (v[hi] - v[lo]);
}

static double std_dev(const std::vector<double> &v) {
	std::vector<double> f;
	for(double x : v) {
		if(std::isfinite(x)) f.push_back(x);
	}
	if(f.empty()) return std::nan("");
	double m = 0.;
	for(double x : f) m += x;
	m /= f.size();
	double s = 0.;
	for(double x : f) s += (x - m) * (x - m);
	return std::sqrt(s / f.size());  // ddof = 0, like numpy
}

std::vector<int> bootstrap_indices(int n_traj, unsigned long long seed, int replicate) {
	std::mt19937_64 rng(seed * 1000003ULL + (unsigned long long) replicate * 7919ULL + 12345ULL);
	std::uniform_int_distribution<int> pick(0, n_traj - 1);
	std::vector<int> idx(n_traj);
	for(auto &i : idx) {
		i = pick(rng);
	}
	return idx;
}

DTrajSet resample(const DTrajSet &trajs, const std::vector<int> &idx) {
	DTrajSet s;
	s.reserve(idx.size());
	for(int i : idx) {
		s.push_back(trajs[i]);
	}
	return s;
}

// ------------------------------------------------------------------ implied timescales
ImpliedTimescales implied_timescales(const DTrajSet &trajs, const std::vector<int> &lags, int k, int n_boot, double dt,
		unsigned long long seed, int n_threads, bool sliding) {
	const int n = number_of_states(trajs);
	const int nl = (int) lags.size();
	ImpliedTimescales r;
	r.lags = lags;
	r.k = k;
	const double nan = std::nan("");
	r.its.assign(nl, std::vector<double>(k, nan));
	r.se = r.lo = r.hi = r.its;
	r.eigenvalues.assign(nl, std::vector<double>(k + 1, nan));
	r.active_fraction.assign(nl, 0.);
	r.n_valid.assign(nl, 0);

	// one MSM per lag on the full data; lags are independent, so they go to different threads
	parallel_for(nl, n_threads, [&](int a) {
		MSM m = MSM::estimate(trajs, lags[a], dt, n, sliding);
		if((int) m.active_set.size() >= k + 1) {
			r.its[a] = m.timescales(k);
			r.eigenvalues[a] = m.eigenvalues(k + 1);
			r.active_fraction[a] = m.active_fraction();
		}
	});

	std::vector<std::vector<std::vector<double>>> boot(n_boot, std::vector<std::vector<double>>(nl, std::vector<double>(k, nan)));
	parallel_for(n_boot, n_threads, [&](int b) {
		DTrajSet sample = resample(trajs, bootstrap_indices((int) trajs.size(), seed, b));
		for(int a = 0; a < nl; a++) {
			try {
				MSM m = MSM::estimate(sample, lags[a], dt, n, sliding);
				if((int) m.active_set.size() >= k + 1) {
					boot[b][a] = m.timescales(k);
				}
			}
			catch(oxDNAException &) {
			}
		}
	});
	for(int a = 0; a < nl; a++) {
		for(int i = 0; i < k; i++) {
			std::vector<double> v;
			for(int b = 0; b < n_boot; b++) {
				v.push_back(boot[b][a][i]);
			}
			r.se[a][i] = std_dev(v);
			r.lo[a][i] = percentile(v, 2.5);
			r.hi[a][i] = percentile(v, 97.5);
		}
		for(int b = 0; b < n_boot; b++) {
			if(std::isfinite(boot[b][a][0])) r.n_valid[a]++;
		}
	}
	return r;
}

bool its_flatness(const ImpliedTimescales &r, int i, int lag_min, double rtol, double z, double *max_rel_dev) {
	std::vector<double> t, s;
	for(size_t a = 0; a < r.lags.size(); a++) {
		if(r.lags[a] >= lag_min) {
			t.push_back(r.its[a][i]);
			s.push_back(r.se[a][i]);
		}
	}
	if(t.size() < 2) return false;
	for(double x : t) {
		if(!std::isfinite(x)) return false;
	}
	std::vector<double> sorted = t;
	std::sort(sorted.begin(), sorted.end());
	size_t h = sorted.size() / 2;
	double med = (sorted.size() % 2) ? sorted[h] : 0.5 * (sorted[h - 1] + sorted[h]);
	bool flat = true;
	double mx = 0.;
	for(size_t a = 0; a < t.size(); a++) {
		double dev = std::fabs(t[a] - med);
		mx = std::max(mx, dev);
		double se = std::isfinite(s[a]) ? s[a] : 0.;
		if(dev > std::max(rtol * med, z * se)) flat = false;
	}
	if(max_rel_dev) *max_rel_dev = mx / med;
	return flat;
}

std::vector<std::vector<int>> metastable_sets(const MSM &m) {
	std::vector<double> w;
	Matrix r;
	m.eigen(2, w, r);
	std::vector<std::vector<int>> sets(2);
	for(size_t i = 0; i < m.active_set.size(); i++) {
		sets[r(i, 1) > 0. ? 1 : 0].push_back(m.active_set[i]);
	}
	std::vector<double> pf = m.pi_full();
	auto weight = [&pf](const std::vector<int> &s) {
		double x = 0.;
		for(int i : s) x += pf[i];
		return x;
	};
	if(weight(sets[0]) < weight(sets[1])) std::swap(sets[0], sets[1]);
	sets.erase(std::remove_if(sets.begin(), sets.end(), [](const std::vector<int> &s) { return s.empty(); }), sets.end());
	return sets;
}

// ------------------------------------------------------------------ Chapman-Kolmogorov
namespace {

// strongly connected set shared by the count matrices of all lags (iterated, as in the Python reference)
std::vector<int> common_active_set(const std::vector<Matrix> &counts, std::vector<int> act = {}) {
	if(act.empty()) {
		act.resize(counts[0].rows);
		for(int i = 0; i < (int) act.size(); i++) act[i] = i;
	}
	while(true) {
		std::vector<int> common = act;
		for(const Matrix &c : counts) {
			const int na = (int) act.size();
			Matrix sub(na, na);
			for(int i = 0; i < na; i++) {
				for(int j = 0; j < na; j++) sub(i, j) = c(act[i], act[j]);
			}
			std::vector<int> big = strongly_connected_sets(sub).front();
			std::vector<int> mapped;
			for(int b : big) mapped.push_back(act[b]);
			std::sort(mapped.begin(), mapped.end());
			std::vector<int> inter;
			std::set_intersection(common.begin(), common.end(), mapped.begin(), mapped.end(), std::back_inserter(inter));
			common = inter;
		}
		if(common.size() == act.size()) return act;
		act = common;
		if(act.size() < 2) throw oxDNAException("chapman_kolmogorov: no common connected set across the lags");
	}
}

// predicted and estimated P(A -> A at k tau), k = 1..K, for every set; models are on the same state space
void ck_curves(const std::vector<MSM> &models, const std::vector<std::vector<int>> &set_local, std::vector<std::vector<double>> &pred,
		std::vector<std::vector<double>> &est, bool &valid) {
	const MSM &m1 = models[0];
	const int n = (int) m1.pi.size();
	valid = true;
	pred.clear();
	est.clear();
	for(const auto &idx : set_local) {
		std::vector<double> p0(n, 0.);
		double s = 0.;
		for(int i : idx) {
			p0[i] = m1.pi[i];
			s += p0[i];
		}
		if(s <= 0.) {
			valid = false;
			return;
		}
		for(auto &x : p0) x /= s;
		std::vector<double> v = p0, pr, es;
		for(const MSM &mk : models) {
			std::vector<double> nv(n, 0.);
			for(int i = 0; i < n; i++) {
				if(v[i] == 0.) continue;
				for(int j = 0; j < n; j++) nv[j] += v[i] * m1.transition_matrix(i, j);
			}
			v = nv;
			double a = 0., b = 0.;
			for(int j : idx) a += v[j];
			for(int i : idx) {
				for(int j : idx) b += p0[i] * mk.transition_matrix(i, j);
			}
			pr.push_back(a);
			es.push_back(b);
		}
		pred.push_back(pr);
		est.push_back(es);
	}
}

}

CKResult chapman_kolmogorov(const DTrajSet &trajs, int lag, const std::vector<std::vector<int>> &sets, int k_max, int n_boot,
		double dt, unsigned long long seed, double z, double atol, int n_threads, bool sliding) {
	const int n = number_of_states(trajs);
	std::vector<int> lags;
	for(int k = 1; k <= k_max; k++) lags.push_back(lag * k);
	std::vector<Matrix> counts(k_max);
	parallel_for(k_max, n_threads, [&](int k) { counts[k] = count_matrix(trajs, lags[k], n, sliding); });

	CKResult r;
	r.k_max = k_max;
	r.lag = lag;
	r.active_set = common_active_set(counts);
	const int na = (int) r.active_set.size();
	std::vector<std::vector<int>> set_local;
	for(const auto &s : sets) {
		std::vector<int> idx;
		for(int i = 0; i < na; i++) {
			if(std::find(s.begin(), s.end(), r.active_set[i]) != s.end()) idx.push_back(i);
		}
		if(idx.empty()) throw oxDNAException("chapman_kolmogorov: a set has no state in the common active set");
		set_local.push_back(idx);
	}
	// models at all lags on the given common set (original labels), restricted count matrices
	auto models_of = [&](const std::vector<Matrix> &cs, const std::vector<int> &act, std::vector<MSM> &models) {
		models.clear();
		const int m = (int) act.size();
		std::vector<int> all(m);
		for(int i = 0; i < m; i++) all[i] = i;
		for(int k = 0; k < k_max; k++) {
			Matrix sub(m, m);
			for(int i = 0; i < m; i++) {
				for(int j = 0; j < m; j++) sub(i, j) = cs[k](act[i], act[j]);
			}
			models.push_back(MSM::from_counts(sub, lags[k], dt, &all));
		}
	};
	auto local_sets = [&](const std::vector<int> &act, std::vector<std::vector<int>> &out) {
		out.clear();
		for(const auto &s : sets) {
			std::vector<int> idx;
			for(int i = 0; i < (int) act.size(); i++) {
				if(std::find(s.begin(), s.end(), act[i]) != s.end()) idx.push_back(i);
			}
			if(idx.empty()) return false;
			out.push_back(idx);
		}
		return true;
	};
	std::vector<MSM> models;
	models_of(counts, r.active_set, models);
	bool valid;
	ck_curves(models, set_local, r.pred, r.est, valid);
	if(!valid) {
		throw oxDNAException("chapman_kolmogorov: a set has zero stationary weight");
	}
	const int ns = (int) sets.size();
	r.diff.assign(ns, std::vector<double>(k_max));
	for(int s = 0; s < ns; s++) {
		for(int k = 0; k < k_max; k++) r.diff[s][k] = r.pred[s][k] - r.est[s][k];
	}

	// bootstrap of (prediction - estimate), models restricted to the full-sample common set
	struct Rep {
		bool valid = false;
		std::vector<std::vector<double>> d;
	};
	std::vector<Rep> reps(n_boot);
	parallel_for(n_boot, n_threads, [&](int b) {
		DTrajSet sample = resample(trajs, bootstrap_indices((int) trajs.size(), seed, b));
		std::vector<Matrix> cs(k_max);
		for(int k = 0; k < k_max; k++) cs[k] = count_matrix(sample, lags[k], n, sliding);
		try {
			// the replicate's own common connected set inside the full-sample one: rarely visited states can
			// lose all incoming counts in a resample, and a reversible MLE on such data does not converge
			std::vector<int> act_b = common_active_set(cs, r.active_set);
			std::vector<std::vector<int>> set_b;
			if(!local_sets(act_b, set_b)) return;
			std::vector<MSM> mb;
			models_of(cs, act_b, mb);
			std::vector<std::vector<double>> p, e;
			bool ok;
			ck_curves(mb, set_b, p, e, ok);
			if(!ok) return;
			reps[b].d.assign(ns, std::vector<double>(k_max));
			for(int s = 0; s < ns; s++) {
				for(int k = 0; k < k_max; k++) reps[b].d[s][k] = p[s][k] - e[s][k];
			}
			reps[b].valid = true;
		}
		catch(oxDNAException &) {
		}
	});
	std::vector<const Rep *> good;
	for(const auto &rep : reps) {
		if(rep.valid) good.push_back(&rep);
	}
	r.n_boot_valid = (int) good.size();
	r.sd.assign(ns, std::vector<double>(k_max, std::nan("")));
	r.ok.assign(ns, std::vector<char>(k_max, 0));
	r.passed = true;
	for(int s = 0; s < ns; s++) {
		for(int k = 0; k < k_max; k++) {
			if(good.size() > 1) {
				std::vector<double> v;
				for(auto g : good) v.push_back(g->d[s][k]);
				r.sd[s][k] = std_dev(v);
			}
			double tol = std::isfinite(r.sd[s][k]) ? z * r.sd[s][k] + atol : std::numeric_limits<double>::infinity();
			r.ok[s][k] = std::fabs(r.diff[s][k]) <= tol;
			if(!r.ok[s][k]) r.passed = false;
		}
	}
	return r;
}

// ------------------------------------------------------------------ sets
void threshold_sets(const std::vector<double> &values, double a_min, double b_max, std::vector<int> &a, std::vector<int> &b) {
	const double eps = 1e-9;
	for(size_t c = 0; c < values.size(); c++) {
		if(values[c] >= a_min - eps) a.push_back((int) c);
		if(values[c] <= b_max + eps) b.push_back((int) c);
	}
}

// ------------------------------------------------------------------ hysteresis kinetics
void hysteresis_times(const std::vector<double> &v, double a_min, double b_max, double dt, HysteresisTimes &h) {
	int state = -1;
	size_t enter = 0;
	for(size_t f = 0; f < v.size(); f++) {
		int s = v[f] >= a_min ? 0 : (v[f] <= b_max ? 1 : -1);
		if(s >= 0 && s != state) {
			if(state >= 0) (state == 0 ? h.a_to_b : h.b_to_a).push_back((f - enter) * dt);
			state = s;
			enter = f;
		}
		if(state == 0) h.time_a += dt;
		else if(state == 1) h.time_b += dt;
	}
}

// ------------------------------------------------------------------ stuck data
bool StuckReport::ok() const {
	for(const auto &f : flags) {
		if(f.severity == "error") return false;
	}
	return true;
}

bool StuckReport::has(const std::string &code) const {
	for(const auto &f : flags) {
		if(f.code == code) return true;
	}
	return false;
}

StuckReport stuck_report(const DTrajSet &trajs, int lag, const std::vector<std::vector<int>> &sets_in, double dt, int min_crossings,
		double min_component_fraction, double max_frozen_fraction, int min_state_counts) {
	StuckReport rep;
	const int n = number_of_states(trajs);
	auto add = [&rep](const char *code, const char *sev, const std::string &msg) { rep.flags.push_back({code, sev, msg}); };
	auto fmt = [](const char *f, double a, double b = 0.) {
		char buf[256];
		snprintf(buf, sizeof(buf), f, a, b);
		return std::string(buf);
	};

	size_t longest = 0;
	int frozen = 0;
	for(auto t : trajs) {
		longest = std::max(longest, t->size());
		std::vector<int> u;
		for(int x : *t) if(x >= 0) u.push_back(x);
		std::sort(u.begin(), u.end());
		u.erase(std::unique(u.begin(), u.end()), u.end());
		if(u.size() <= 1) frozen++;
	}
	rep.frozen_fraction = trajs.empty() ? 0. : (double) frozen / trajs.size();
	if(rep.frozen_fraction > max_frozen_fraction) {
		add("frozen_trajectories", "error", fmt("%.2f of the trajectories visit a single discrete state", rep.frozen_fraction));
	}

	Matrix c = count_matrix(trajs, lag, n);
	std::vector<long long> sc = state_counts(trajs, n);
	long long total_frames = 0;
	int populated = 0;
	for(long long x : sc) {
		total_frames += x;
		if(x > 0) populated++;
	}
	auto comps = strongly_connected_sets(c);
	int big = 0;
	for(const auto &comp : comps) {
		long long f = 0;
		for(int i : comp) f += sc[i];
		if((double) f / std::max(total_frames, 1LL) >= min_component_fraction) big++;
	}
	if(big > 1) {
		add("disconnected", "error", fmt("%.0f strongly connected components hold >= the minimum fraction of the frames (lag %.0f)", (double) big, (double) lag));
	}
	std::vector<int> act = comps.front();
	std::sort(act.begin(), act.end());
	if((int) act.size() < std::max(2., 0.5 * populated)) {
		add("small_active_set", "warn", fmt("active set has %.0f of %.0f populated states", (double) act.size(), (double) populated));
	}
	int sparse = 0;
	for(long long x : sc) if(x > 0 && x < min_state_counts) sparse++;
	if(sparse > 0.2 * std::max(populated, 1)) {
		add("sparse_states", "warn", fmt("%.0f populated states have few frames", (double) sparse));
	}

	std::vector<std::vector<int>> sets = sets_in;
	if(act.size() >= 3) {
		MSM m = MSM::from_counts(c, lag, dt, &act);
		double t1 = m.timescales(1)[0];
		if(std::isfinite(t1) && t1 > longest * dt) {
			add("its_unresolved", "warn", fmt("slowest implied timescale %.3g exceeds the longest trajectory %.3g", t1, longest * dt));
		}
		if(sets.empty() && big == 1) sets = metastable_sets(m);
	}
	if(!sets.empty()) {
		std::vector<int> lab(n, -1);
		for(size_t i = 0; i < sets.size(); i++) {
			for(int s : sets[i]) lab[s] = (int) i;
		}
		const int k = (int) sets.size();
		for(int i = 0; i < k; i++) {
			long long v = 0;
			for(int s : sets[i]) v += sc[s];
			if(v == 0) add("set_unvisited", "error", fmt("set %.0f holds no frame", (double) i));
		}
		rep.set_transitions.assign(k, std::vector<long long>(k, 0));
		int mixed = 0;
		for(auto tp : trajs) {
			const DTraj &t = *tp;
			// non-overlapping windows; windows outside every set are skipped, so a transition through intermediate
			// states counts as a change of the last visited set
			int a = -1;
			for(int i = 0; i < (int) t.size(); i += lag) {
				int b = t[i] >= 0 ? lab[t[i]] : -1;
				if(b < 0) continue;
				if(a >= 0) rep.set_transitions[a][b]++;
				a = b;
			}
			std::vector<char> seen(k, 0);
			for(int x : t) if(x >= 0 && lab[x] >= 0) seen[lab[x]] = 1;
			if(std::count(seen.begin(), seen.end(), 1) > 1) mixed++;
		}
		rep.mixing_fraction = trajs.empty() ? 0. : (double) mixed / trajs.size();
		if(k >= 2) {
			long long min_out = std::numeric_limits<long long>::max(), min_in = min_out;
			for(int i = 0; i < k; i++) {
				long long out = 0, in = 0;
				for(int j = 0; j < k; j++) {
					if(i == j) continue;
					out += rep.set_transitions[i][j];
					in += rep.set_transitions[j][i];
				}
				min_out = std::min(min_out, out);
				min_in = std::min(min_in, in);
			}
			if(min_out < min_crossings || min_in < min_crossings) {
				add("few_crossings", "error", fmt("fewer than %.0f transitions between the sets in some direction (lag %.0f)", (double) min_crossings, (double) lag));
			}
		}
	}
	return rep;
}

}
