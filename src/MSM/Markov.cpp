/**
 * @file Markov.cpp
 *
 * Reversible MLE. With C the count matrix, c_i = sum_j C_ij and X the (symmetric) matrix of
 * stationary fluxes, the maximum of the likelihood sum C_ij ln(X_ij / X_i) under X = X^T is the
 * fixed point of
 *     X_ij <- (C_ij + C_ji) / (c_i / X_i + c_j / X_j),   X_i = sum_j X_ij.
 * Then T_ij = X_ij / X_i and pi_i = X_i / sum X. The update is invariant to the scale of X, so we
 * renormalise every sweep. Convergence is declared when max |T_new - T_old| < tol.
 *
 * The plain iteration needs tens of thousands of sweeps for metastable data (the contraction rate
 * approaches 1 with the ratio of timescales), so it is wrapped in SQUAREM (Varadhan & Roland 2008):
 * ~100 times fewer map evaluations for the same optimum (measured, see docs/source/msm.md).
 */
#include "Markov.h"

#include "../Utilities/oxDNAException.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace msm {

DTrajSet as_set(const std::vector<DTraj> &trajs) {
	DTrajSet s;
	s.reserve(trajs.size());
	for(const auto &t : trajs) {
		s.push_back(&t);
	}
	return s;
}

int number_of_states(const DTrajSet &trajs) {
	int m = -1;
	for(auto t : trajs) {
		for(int x : *t) {
			m = std::max(m, x);
		}
	}
	return m + 1;
}

std::vector<long long> state_counts(const DTrajSet &trajs, int n_states) {
	std::vector<long long> c(n_states, 0);
	for(auto t : trajs) {
		for(int x : *t) {
			if(x >= 0 && x < n_states) {
				c[x]++;
			}
		}
	}
	return c;
}

Matrix count_matrix(const DTrajSet &trajs, int lag, int n_states, bool sliding) {
	if(lag < 1) {
		throw oxDNAException("count_matrix: lag must be >= 1 frame");
	}
	Matrix c(n_states, n_states, 0.);
	for(auto tp : trajs) {
		const DTraj &t = *tp;
		int n = (int) t.size();
		int step = sliding ? 1 : lag;
		for(int i = 0; i + lag < n; i += step) {
			int a = t[i];
			int b = t[i + lag];
			if(a >= 0 && b >= 0) {
				c(a, b) += 1.;
			}
		}
	}
	return c;
}

namespace {

struct Tarjan {
	const Matrix &c;
	int n;
	std::vector<int> index, low, comp_of;
	std::vector<char> on_stack;
	std::vector<int> stack;
	int counter = 0;
	int n_comp = 0;

	Tarjan(const Matrix &c_) : c(c_), n(c_.rows), index(n, -1), low(n, 0), comp_of(n, -1), on_stack(n, 0) {}

	// iterative version of Tarjan's algorithm (no recursion depth problems for thousands of states)
	void run() {
		for(int s = 0; s < n; s++) {
			if(index[s] != -1) {
				continue;
			}
			std::vector<std::pair<int, int>> call;  // (node, next neighbour to look at)
			call.push_back({s, 0});
			index[s] = low[s] = counter++;
			stack.push_back(s);
			on_stack[s] = 1;
			while(!call.empty()) {
				int v = call.back().first;
				int &w = call.back().second;
				bool descended = false;
				while(w < n) {
					int u = w++;
					if(c(v, u) <= 0.) {
						continue;
					}
					if(index[u] == -1) {
						index[u] = low[u] = counter++;
						stack.push_back(u);
						on_stack[u] = 1;
						call.push_back({u, 0});
						descended = true;
						break;
					}
					else if(on_stack[u]) {
						low[v] = std::min(low[v], index[u]);
					}
				}
				if(descended) {
					continue;
				}
				if(low[v] == index[v]) {
					while(true) {
						int u = stack.back();
						stack.pop_back();
						on_stack[u] = 0;
						comp_of[u] = n_comp;
						if(u == v) {
							break;
						}
					}
					n_comp++;
				}
				call.pop_back();
				if(!call.empty()) {
					int parent = call.back().first;
					low[parent] = std::min(low[parent], low[v]);
				}
			}
		}
	}
};

}

std::vector<std::vector<int>> strongly_connected_sets(const Matrix &c) {
	Tarjan t(c);
	t.run();
	std::vector<std::vector<int>> sets(t.n_comp);
	for(int i = 0; i < t.n; i++) {
		sets[t.comp_of[i]].push_back(i);
	}
	std::vector<double> weight(t.n_comp, 0.);
	for(int k = 0; k < t.n_comp; k++) {
		for(int i : sets[k]) {
			for(int j : sets[k]) {
				weight[k] += c(i, j);
			}
		}
	}
	std::vector<int> order(t.n_comp);
	std::iota(order.begin(), order.end(), 0);
	std::stable_sort(order.begin(), order.end(), [&weight](int a, int b) { return weight[a] > weight[b]; });
	std::vector<std::vector<int>> out;
	for(int k : order) {
		out.push_back(sets[k]);
	}
	return out;
}

int reversible_mle(const Matrix &c, Matrix &t, std::vector<double> &pi, int maxiter, double tol, bool accelerate) {
	const int n = c.rows;
	std::vector<double> ci(n, 0.);
	for(int i = 0; i < n; i++) {
		for(int j = 0; j < n; j++) {
			ci[i] += c(i, j);
		}
		if(ci[i] <= 0.) {
			throw oxDNAException("reversible_mle: state %d has no outgoing counts; restrict to the connected set", i);
		}
	}
	Matrix cs(n, n);
	double total = 0.;
	for(int i = 0; i < n; i++) {
		for(int j = 0; j < n; j++) {
			cs(i, j) = c(i, j) + c(j, i);
			total += cs(i, j);
		}
	}
	const size_t nn = (size_t) n * n;
	std::vector<double> a(n);

	// one evaluation of the fixed-point map (normalised to sum 1)
	auto fixed_point_map = [&](const std::vector<double> &x, std::vector<double> &out) {
		for(int i = 0; i < n; i++) {
			double s = 0.;
			for(int j = 0; j < n; j++) s += x[(size_t) i * n + j];
			a[i] = ci[i] / s;
		}
		double sum = 0.;
		for(int i = 0; i < n; i++) {
			for(int j = 0; j < n; j++) {
				double v = cs(i, j) > 0. ? cs(i, j) / (a[i] + a[j]) : 0.;
				out[(size_t) i * n + j] = v;
				sum += v;
			}
		}
		for(auto &v : out) v /= sum;
	};
	auto transition_of = [&](const std::vector<double> &x, Matrix &dst) {
		for(int i = 0; i < n; i++) {
			double s = 0.;
			for(int j = 0; j < n; j++) s += x[(size_t) i * n + j];
			for(int j = 0; j < n; j++) dst(i, j) = x[(size_t) i * n + j] / s;
		}
	};
	auto log_likelihood = [&](const std::vector<double> &x) {
		double ll = 0.;
		for(int i = 0; i < n; i++) {
			double s = 0.;
			for(int j = 0; j < n; j++) s += x[(size_t) i * n + j];
			for(int j = 0; j < n; j++) {
				if(c(i, j) > 0.) ll += c(i, j) * std::log(x[(size_t) i * n + j] / s);
			}
		}
		return ll;
	};

	std::vector<double> x(nn), x1(nn), x2(nn), xn(nn);
	for(size_t k = 0; k < nn; k++) x[k] = cs.data[k] / total;
	t = Matrix(n, n);
	transition_of(x, t);
	Matrix t_new(n, n);
	int nev = 0;
	while(nev < maxiter) {
		if(accelerate) {
			// SQUAREM (Varadhan & Roland 2008): squared extrapolation of two map steps, stabilised by a third;
			// the plain second step is kept if the extrapolation lowers the likelihood
			fixed_point_map(x, x1);
			fixed_point_map(x1, x2);
			nev += 2;
			double rr = 0., vv = 0.;
			for(size_t k = 0; k < nn; k++) {
				double r = x1[k] - x[k];
				double v = x2[k] - x1[k] - r;
				rr += r * r;
				vv += v * v;
			}
			if(vv <= 0.) {
				xn = x2;
			}
			else {
				double alpha = std::min(-std::sqrt(rr / vv), -1.);
				double sum = 0.;
				for(size_t k = 0; k < nn; k++) {
					double r = x1[k] - x[k];
					double v = x2[k] - x1[k] - r;
					double val = cs.data[k] > 0. ? std::max(x[k] - 2. * alpha * r + alpha * alpha * v, 1e-300) : 0.;
					xn[k] = val;
					sum += val;
				}
				for(auto &v : xn) v /= sum;
				fixed_point_map(xn, xn);
				nev++;
				if(log_likelihood(xn) < log_likelihood(x2) - 1e-12) xn = x2;
			}
		}
		else {
			fixed_point_map(x, xn);
			nev++;
		}
		transition_of(xn, t_new);
		double delta = 0.;
		for(size_t k = 0; k < t.data.size(); k++) delta = std::max(delta, std::fabs(t_new.data[k] - t.data[k]));
		std::swap(t.data, t_new.data);
		std::swap(x, xn);
		if(delta < tol) break;
	}
	pi.assign(n, 0.);
	double s = 0.;
	for(int i = 0; i < n; i++) {
		for(int j = 0; j < n; j++) pi[i] += x[(size_t) i * n + j];
		s += pi[i];
	}
	for(auto &p : pi) p /= s;
	return nev;
}

MSM MSM::from_counts(const Matrix &c, int lag, double dt, const std::vector<int> *active) {
	MSM m;
	m.n_states = c.rows;
	m.lag = lag;
	m.dt = dt;
	m.counts = c;
	if(active) {
		m.active_set = *active;
	}
	else {
		m.active_set = strongly_connected_sets(c).front();
	}
	std::sort(m.active_set.begin(), m.active_set.end());
	const int na = (int) m.active_set.size();
	Matrix sub(na, na);
	for(int i = 0; i < na; i++) {
		for(int j = 0; j < na; j++) {
			sub(i, j) = c(m.active_set[i], m.active_set[j]);
		}
	}
	m.mle_iterations = reversible_mle(sub, m.transition_matrix, m.pi);
	return m;
}

MSM MSM::estimate(const DTrajSet &trajs, int lag, double dt, int n_states, bool sliding) {
	return from_counts(count_matrix(trajs, lag, n_states, sliding), lag, dt);
}

void MSM::eigen(int k, std::vector<double> &values, Matrix &right) const {
	const int n = (int) pi.size();
	Matrix sym(n, n);
	std::vector<double> s(n);
	for(int i = 0; i < n; i++) {
		s[i] = std::sqrt(pi[i]);
	}
	for(int i = 0; i < n; i++) {
		for(int j = 0; j < n; j++) {
			sym(i, j) = s[i] * transition_matrix(i, j) / s[j];
		}
	}
	std::vector<double> w;
	Matrix v;
	symmetric_eigen(sym, w, v);
	k = std::min(k, n);
	values.assign(w.begin(), w.begin() + k);
	right = Matrix(n, k);
	for(int i = 0; i < n; i++) {
		for(int c = 0; c < k; c++) {
			right(i, c) = v(i, c) / s[i];
		}
	}
}

std::vector<double> MSM::eigenvalues(int k) const {
	std::vector<double> w;
	Matrix r;
	eigen(k, w, r);
	return w;
}

std::vector<double> MSM::timescales(int k) const {
	std::vector<double> w = eigenvalues(k + 1);
	std::vector<double> out;
	for(size_t i = 1; i < w.size(); i++) {
		double l = w[i];
		if(l <= 0.) {
			out.push_back(std::nan(""));
		}
		else if(l >= 1.) {
			out.push_back(std::numeric_limits<double>::infinity());
		}
		else {
			out.push_back(-lag_time() / std::log(l));
		}
	}
	return out;
}

std::vector<double> MSM::pi_full() const {
	std::vector<double> p(n_states, 0.);
	for(size_t i = 0; i < active_set.size(); i++) {
		p[active_set[i]] = pi[i];
	}
	return p;
}

double MSM::active_fraction() const {
	double in = 0., all = 0.;
	for(int i = 0; i < counts.rows; i++) {
		for(int j = 0; j < counts.cols; j++) {
			all += counts(i, j);
		}
	}
	for(int i : active_set) {
		for(int j : active_set) {
			in += counts(i, j);
		}
	}
	return in / std::max(all, 1.);
}

int MSM::local_index(int state) const {
	auto it = std::lower_bound(active_set.begin(), active_set.end(), state);
	return (it != active_set.end() && *it == state) ? (int) (it - active_set.begin()) : -1;
}

}
