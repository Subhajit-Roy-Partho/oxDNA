/**
 * @file TPT.cpp
 *
 * Committor: q+ solves (I - T) q = 0 outside A and B with q = 0 on A, q = 1 on B. The backward
 * committor is the forward committor of the time-reversed chain T~_ij = pi_j T_ji / pi_i with the
 * roles of A and B exchanged. The reactive flux is f_ij = pi_i q-_i T_ij q+_j (i != j) and the net
 * flux max(f_ij - f_ji, 0).
 */
#include "TPT.h"

#include "../Utilities/oxDNAException.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace msm {

namespace {

void check_sets(const Matrix &t, const std::vector<int> &a, const std::vector<int> &b) {
	if(a.empty() || b.empty()) {
		throw oxDNAException("TPT: empty set");
	}
	std::vector<char> in_a(t.rows, 0);
	for(int i : a) {
		if(i < 0 || i >= t.rows) throw oxDNAException("TPT: state %d out of range", i);
		in_a[i] = 1;
	}
	for(int i : b) {
		if(i < 0 || i >= t.rows) throw oxDNAException("TPT: state %d out of range", i);
		if(in_a[i]) throw oxDNAException("TPT: sets A and B overlap (state %d)", i);
	}
}

// probability to hit dst before src, starting from each state, for the chain tm
std::vector<double> hit_probability(const Matrix &tm, const std::vector<int> &src, const std::vector<int> &dst) {
	const int n = tm.rows;
	std::vector<char> fixed(n, 0);
	std::vector<double> q(n, 0.);
	for(int i : src) fixed[i] = 1;
	for(int i : dst) {
		fixed[i] = 1;
		q[i] = 1.;
	}
	std::vector<int> inter;
	for(int i = 0; i < n; i++) {
		if(!fixed[i]) inter.push_back(i);
	}
	if(inter.empty()) {
		return q;
	}
	const int m = (int) inter.size();
	Matrix lhs(m, m);
	std::vector<double> rhs(m, 0.);
	for(int r = 0; r < m; r++) {
		for(int c = 0; c < m; c++) {
			lhs(r, c) = (r == c ? 1. : 0.) - tm(inter[r], inter[c]);
		}
		for(int d : dst) {
			rhs[r] += tm(inter[r], d);
		}
	}
	std::vector<double> sol = solve_linear(lhs, rhs);
	for(int r = 0; r < m; r++) {
		q[inter[r]] = sol[r];
	}
	return q;
}

}

void committors(const Matrix &t, const std::vector<double> &pi, const std::vector<int> &a, const std::vector<int> &b,
		std::vector<double> &q_plus, std::vector<double> &q_minus) {
	check_sets(t, a, b);
	q_plus = hit_probability(t, a, b);
	const int n = t.rows;
	Matrix trev(n, n);
	for(int i = 0; i < n; i++) {
		for(int j = 0; j < n; j++) {
			trev(i, j) = pi[j] * t(j, i) / pi[i];
		}
	}
	q_minus = hit_probability(trev, b, a);
}

std::vector<double> mfpt_to_set(const Matrix &t, const std::vector<int> &b, double lag_time) {
	const int n = t.rows;
	std::vector<char> in_b(n, 0);
	for(int i : b) in_b[i] = 1;
	std::vector<int> out;
	for(int i = 0; i < n; i++) {
		if(!in_b[i]) out.push_back(i);
	}
	std::vector<double> m(n, 0.);
	if(out.empty()) {
		return m;
	}
	const int k = (int) out.size();
	Matrix lhs(k, k);
	for(int r = 0; r < k; r++) {
		for(int c = 0; c < k; c++) {
			lhs(r, c) = (r == c ? 1. : 0.) - t(out[r], out[c]);
		}
	}
	std::vector<double> sol = solve_linear(lhs, std::vector<double>(k, lag_time));
	for(int r = 0; r < k; r++) {
		m[out[r]] = sol[r];
	}
	return m;
}

TPTResult tpt_rates(const Matrix &t, const std::vector<double> &pi, const std::vector<int> &a, const std::vector<int> &b, double lag_time) {
	TPTResult r;
	committors(t, pi, a, b, r.q_plus, r.q_minus);
	const int n = t.rows;
	std::vector<char> in_a(n, 0);
	for(int i : a) in_a[i] = 1;
	auto flux = [&](int i, int j) { return pi[i] * r.q_minus[i] * t(i, j) * r.q_plus[j]; };
	for(int i = 0; i < n; i++) {
		if(!in_a[i]) continue;
		for(int j = 0; j < n; j++) {
			if(in_a[j] || i == j) continue;
			r.flux += std::max(flux(i, j) - flux(j, i), 0.);
		}
	}
	double mass = 0.;
	for(int i = 0; i < n; i++) mass += pi[i] * r.q_minus[i];
	r.rate = mass > 0. ? r.flux / (lag_time * mass) : std::nan("");
	r.mfpt_tpt = (std::isfinite(r.rate) && r.rate > 0.) ? 1. / r.rate : std::numeric_limits<double>::infinity();
	std::vector<double> m = mfpt_to_set(t, b, lag_time);
	double wa = 0., s = 0.;
	for(int i : a) {
		wa += pi[i];
		s += pi[i] * m[i];
	}
	r.mfpt_hit = s / wa;
	for(int i : a) r.pi_a += pi[i];
	for(int i : b) r.pi_b += pi[i];
	return r;
}

}
