/*
 * freeenergy.cpp - see freeenergy.h.
 */
#include "freeenergy.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace oxdiag {

Matrix harmonic_bias(const Vec &centers, const Vec &kappas, const Vec &x) {
	Matrix u(centers.size(), x.size());
	for(size_t k = 0; k < centers.size(); k++) {
		const double kap = kappas.size() == 1 ? kappas[0] : kappas[k];
		for(size_t b = 0; b < x.size(); b++) {
			u(k, b) = 0.5 * kap * (x[b] - centers[k]) * (x[b] - centers[k]);
		}
	}
	return u;
}

// ---------------------------------------------------------------- dual of the WHAM/MBAR equations
namespace {

struct DualState {
	double S = 0.;
	Vec grad;
	Matrix hess;
};

/// Evaluate the dual at f.  Samples are processed in chunks (optionally in threads) with private accumulators.
/// If `lse_out` is given it receives ln D_n per sample.
void dual(const Vec &f, const Vec &logn, const Matrix &u, const Vec &w, int threads, DualState &st, Vec *lse_out = nullptr, bool want_hess = true) {
	const size_t K = logn.size(), n = u.cols;
	const size_t nchunks = std::max<size_t>(1, std::min<size_t>((size_t) threads, n / 256 + 1));
	std::vector<Vec> occ(nchunks, Vec(K, 0.));
	std::vector<Matrix> hh(nchunks, Matrix(want_hess ? K : 0, want_hess ? K : 0));
	Vec part_s(nchunks, 0.);
	if(lse_out) {
		lse_out->assign(n, 0.);
	}
	const size_t chunk = (n + nchunks - 1) / nchunks;
	parallel_for(nchunks, (int) nchunks, [&](size_t c0, size_t c1) {
		for(size_t c = c0; c < c1; c++) {
			const size_t b = c * chunk, e = std::min(n, b + chunk);
			Vec a(K), p(K);
			for(size_t i = b; i < e; i++) {
				for(size_t k = 0; k < K; k++) {
					a[k] = logn[k] + f[k] - u(k, i);
				}
				const double lse = logsumexp(a.data(), K);
				if(lse_out) {
					(*lse_out)[i] = lse;
				}
				part_s[c] += w[i] * lse;
				for(size_t k = 0; k < K; k++) {
					p[k] = std::exp(a[k] - lse) * w[i];
					occ[c][k] += p[k];
				}
				if(want_hess) {
					const double inv_w = w[i] > 0. ? 1. / w[i] : 0.;
					for(size_t k = 0; k < K; k++) {
						for(size_t l = k; l < K; l++) {
							hh[c](k, l) -= p[k] * p[l] * inv_w;
						}
					}
				}
			}
		}
	});
	st.S = 0.;
	st.grad.assign(K, 0.);
	Vec tot(K, 0.);
	for(size_t c = 0; c < nchunks; c++) {
		st.S += part_s[c];
		for(size_t k = 0; k < K; k++) {
			tot[k] += occ[c][k];
		}
	}
	for(size_t k = 0; k < K; k++) {
		st.S -= std::exp(logn[k]) * f[k];
		st.grad[k] = tot[k] - std::exp(logn[k]);
	}
	if(want_hess) {
		st.hess = Matrix(K, K);
		for(size_t k = 0; k < K; k++) {
			for(size_t l = k; l < K; l++) {
				double s = 0.;
				for(size_t c = 0; c < nchunks; c++) {
					s += hh[c](k, l);
				}
				st.hess(k, l) = st.hess(l, k) = s;
			}
			st.hess(k, k) += tot[k];
		}
	}
}

/// Damped Newton on the dual with gauge f_0 = 0.  If the plain Newton step fails the line search a Levenberg-Marquardt
/// diagonal shift is added (a few attempts), which also handles nearly disconnected windows.
Vec solve_dual(const Vec &logn, const Matrix &u, const Vec &w, const Vec *f0, double tol, int max_iter, int self_consistent_steps, int threads, SolverInfo &info) {
	const size_t K = logn.size(), n = u.cols;
	double ntot = 0.;
	for(size_t k = 0; k < K; k++) {
		ntot += std::exp(logn[k]);
	}
	Vec f(K, 0.);
	if(f0) {
		for(size_t k = 0; k < K; k++) {
			f[k] = (*f0)[k] - (*f0)[0];
		}
	}
	// classic fixed-point iterations: f_i = -ln sum_n w_n exp(-u_in) / D_n, a robust start for MBAR
	for(int it = 0; it < self_consistent_steps; it++) {
		Vec lse(n), a(K);
		for(size_t i = 0; i < n; i++) {
			for(size_t k = 0; k < K; k++) {
				a[k] = logn[k] + f[k] - u(k, i);
			}
			lse[i] = logsumexp(a.data(), K);
		}
		Vec fn(K);
		Vec t(n);
		for(size_t k = 0; k < K; k++) {
			for(size_t i = 0; i < n; i++) {
				t[i] = -u(k, i) - lse[i] + std::log(w[i] > 0. ? w[i] : 1e-300);
			}
			fn[k] = -logsumexp(t.data(), n);
		}
		double dmax = 0.;
		const double shift = fn[0]; // gauge f_0 = 0
		for(size_t k = 0; k < K; k++) {
			fn[k] -= shift;
			dmax = std::max(dmax, std::fabs(fn[k] - f[k]));
		}
		f = fn;
		if(dmax < 1e-8) {
			break;
		}
	}
	DualState st;
	dual(f, logn, u, w, threads, st);
	int it = 0;
	for(it = 1; it <= max_iter; it++) {
		double gmax = 0.;
		for(size_t k = 0; k < K; k++) {
			gmax = std::max(gmax, std::fabs(st.grad[k]));
		}
		if(gmax / ntot < tol) {
			break;
		}
		bool accepted = false;
		double lambda = 0.;
		for(int attempt = 0; attempt < 8 && !accepted; attempt++) {
			Matrix H(K - 1, K - 1);
			Vec g(K - 1);
			for(size_t k = 1; k < K; k++) {
				g[k - 1] = -st.grad[k];
				for(size_t l = 1; l < K; l++) {
					H(k - 1, l - 1) = st.hess(k, l);
				}
				H(k - 1, k - 1) += 1e-14 * ntot + lambda * std::max(st.hess(k, k), 1e-12 * ntot);
			}
			Vec step;
			if(K > 1 && !solve_linear(H, g, step)) {
				lambda = lambda == 0. ? 1e-8 : lambda * 100.;
				continue;
			}
			double slope = 0.;
			for(size_t k = 1; k < K; k++) {
				slope += st.grad[k] * step[k - 1];
			}
			double t = 1.;
			DualState nst;
			for(int ls = 0; ls < 50; ls++) {
				Vec fn = f;
				for(size_t k = 1; k < K; k++) {
					fn[k] += t * step[k - 1];
				}
				dual(fn, logn, u, w, threads, nst);
				if(nst.S <= st.S + 1e-4 * t * slope + 1e-12 * std::fabs(st.S)) {
					f = fn;
					st = nst;
					accepted = true;
					break;
				}
				t *= 0.5;
			}
			if(!accepted) {
				lambda = lambda == 0. ? 1e-8 : lambda * 100.;
			}
		}
		if(!accepted) {
			break;
		}
	}
	double gmax = 0.;
	for(size_t k = 0; k < K; k++) {
		gmax = std::max(gmax, std::fabs(st.grad[k]));
	}
	info.grad_norm = gmax / ntot;
	info.converged = info.grad_norm < std::max(tol, 1e-9);
	info.n_iter = it;
	bool connected = true;
	if(K > 1) {
		Matrix H(K - 1, K - 1);
		for(size_t k = 1; k < K; k++) {
			for(size_t l = 1; l < K; l++) {
				H(k - 1, l - 1) = st.hess(k, l);
			}
		}
		const Vec ev = symmetric_eigenvalues(H);
		connected = ev.front() > 1e-9 * std::max(ev.back(), 1e-300);
	}
	info.connected = connected;
	return f;
}

} // namespace

// ---------------------------------------------------------------- WHAM
WhamResult wham(const Matrix &counts_in, const Matrix &u, const Vec *n_eff, const Vec *f0, double tol, int threads) {
	const size_t K = counts_in.rows, B = counts_in.cols;
	Matrix counts = counts_in;
	if(n_eff) {
		for(size_t k = 0; k < K; k++) {
			double nk0 = 0.;
			for(size_t b = 0; b < B; b++) {
				nk0 += counts(k, b);
			}
			const double s = std::min((*n_eff)[k] / (nk0 > 0. ? nk0 : 1.), 1.);
			for(size_t b = 0; b < B; b++) {
				counts(k, b) *= s;
			}
		}
	}
	Vec nk(K, 0.), h(B, 0.);
	for(size_t k = 0; k < K; k++) {
		for(size_t b = 0; b < B; b++) {
			nk[k] += counts(k, b);
			h[b] += counts(k, b);
		}
	}
	std::vector<size_t> live, occ;
	for(size_t k = 0; k < K; k++) {
		if(nk[k] > 0.) {
			live.push_back(k);
		}
	}
	for(size_t b = 0; b < B; b++) {
		if(h[b] > 0.) {
			occ.push_back(b);
		}
	}
	WhamResult res;
	res.p.assign(B, 0.);
	res.f.assign(K, 0.);
	if(live.empty()) {
		return res;
	}
	Vec logn(live.size()), w(occ.size());
	Matrix uu(live.size(), occ.size());
	for(size_t i = 0; i < live.size(); i++) {
		logn[i] = std::log(nk[live[i]]);
		for(size_t j = 0; j < occ.size(); j++) {
			uu(i, j) = u(live[i], occ[j]);
		}
	}
	for(size_t j = 0; j < occ.size(); j++) {
		w[j] = h[occ[j]];
	}
	Vec f0live;
	if(f0) {
		for(size_t i = 0; i < live.size(); i++) {
			f0live.push_back((*f0)[live[i]]);
		}
	}
	const Vec fl = solve_dual(logn, uu, w, f0 ? &f0live : nullptr, tol, 500, 0, threads, res.info);
	Vec a(live.size());
	double psum = 0.;
	for(size_t j = 0; j < occ.size(); j++) {
		for(size_t i = 0; i < live.size(); i++) {
			a[i] = logn[i] + fl[i] - uu(i, j);
		}
		res.p[occ[j]] = h[occ[j]] * std::exp(-logsumexp(a.data(), live.size()));
		psum += res.p[occ[j]];
	}
	for(size_t b = 0; b < B; b++) {
		res.p[b] /= psum;
	}
	for(size_t i = 0; i < live.size(); i++) {
		res.f[live[i]] = fl[i];
	}
	return res;
}

// ---------------------------------------------------------------- MBAR
MbarResult mbar(const Matrix &u_kn, const Vec &n_k, const Vec *weights, double tol, int threads) {
	MbarResult r;
	const size_t K = u_kn.rows, n = u_kn.cols;
	r.u = u_kn;
	r.n_k = n_k;
	r.weights = weights ? *weights : Vec(n, 1.);
	Vec logn(K);
	for(size_t k = 0; k < K; k++) {
		logn[k] = std::log(n_k[k]);
	}
	r.f = solve_dual(logn, u_kn, r.weights, nullptr, tol, 500, 30, threads, r.info);
	Vec a(K);
	r.log_denominator.resize(n);
	for(size_t i = 0; i < n; i++) {
		for(size_t k = 0; k < K; k++) {
			a[k] = logn[k] + r.f[k] - u_kn(k, i);
		}
		r.log_denominator[i] = logsumexp(a.data(), K);
	}
	return r;
}

MbarResult mbar_from_histograms(const Matrix &counts, const Matrix &u, std::vector<size_t> &occupied, int threads) {
	const size_t K = counts.rows, B = counts.cols;
	occupied.clear();
	Vec h(B, 0.), nk(K, 0.);
	for(size_t k = 0; k < K; k++) {
		for(size_t b = 0; b < B; b++) {
			h[b] += counts(k, b);
			nk[k] += counts(k, b);
		}
	}
	for(size_t b = 0; b < B; b++) {
		if(h[b] > 0.) {
			occupied.push_back(b);
		}
	}
	Matrix uu(K, occupied.size());
	Vec w(occupied.size());
	for(size_t j = 0; j < occupied.size(); j++) {
		w[j] = h[occupied[j]];
		for(size_t k = 0; k < K; k++) {
			uu(k, j) = u(k, occupied[j]);
		}
	}
	return mbar(uu, nk, &w, 1e-10, threads);
}

Vec MbarResult::unbiased_weights() const {
	Vec w(weights.size());
	double s = 0.;
	for(size_t i = 0; i < w.size(); i++) {
		w[i] = weights[i] * std::exp(-log_denominator[i]);
		s += w[i];
	}
	for(size_t i = 0; i < w.size(); i++) {
		w[i] /= s;
	}
	return w;
}

Matrix MbarResult::overlap_matrix() const {
	const size_t K = f.size(), n = weights.size();
	Matrix O(K, K);
	for(size_t i = 0; i < n; i++) {
		Vec W(K);
		for(size_t k = 0; k < K; k++) {
			W[k] = std::exp(f[k] - u(k, i) - log_denominator[i]);
		}
		for(size_t a = 0; a < K; a++) {
			for(size_t b = 0; b < K; b++) {
				O(a, b) += weights[i] * W[a] * W[b] * n_k[b];
			}
		}
	}
	return O;
}

// ---------------------------------------------------------------- delta-G
bool delta_g(const Vec &p, const Vec &q, double q_fold, double &out) {
	double hi = 0., lo = 0.;
	for(size_t i = 0; i < p.size(); i++) {
		(q[i] >= q_fold ? hi : lo) += p[i];
	}
	if(hi <= 0. || lo <= 0.) {
		return false;
	}
	out = -std::log(hi / lo);
	return true;
}

DeltaGScan delta_g_scan(const Vec &p, const Vec &q, double q_fold, const Vec &offsets, double max_range) {
	DeltaGScan s;
	s.offsets = offsets;
	double lo = INFINITY, hi = -INFINITY;
	int ndef = 0;
	for(size_t i = 0; i < offsets.size(); i++) {
		double v;
		if(delta_g(p, q, q_fold + offsets[i], v)) {
			s.values.push_back(v);
			lo = std::min(lo, v);
			hi = std::max(hi, v);
			ndef++;
		}
		else {
			s.values.push_back(NAN);
		}
	}
	s.all_defined = ndef == (int) offsets.size();
	if(ndef > 0) {
		s.range = hi - lo;
	}
	s.robust = s.all_defined && s.range <= max_range;
	return s;
}

// ---------------------------------------------------------------- Bayesian bootstrap
BlockHistograms block_histograms(const std::vector<int> &bin_series, size_t n_bins, double tau) {
	BlockHistograms bh;
	const size_t n = bin_series.size();
	size_t b = std::max<size_t>(1, (size_t) std::ceil(2. * tau));
	if(n / b < 10) {
		b = std::max<size_t>(1, n / 10);
		bh.ess_limited = true;
	}
	const size_t nb = std::max<size_t>(n / b, 1);
	bh.block_length = b;
	bh.hist = Matrix(nb, n_bins);
	for(size_t j = 0; j < nb; j++) {
		for(size_t i = j * b; i < std::min(n, (j + 1) * b); i++) {
			bh.hist(j, (size_t) bin_series[i]) += 1.;
		}
	}
	return bh;
}

static double percentile_sorted(const Vec &sorted, double pct) {
	const double pos = pct / 100. * (double) (sorted.size() - 1);
	const size_t lo = (size_t) std::floor(pos), hi = std::min(sorted.size() - 1, lo + 1);
	return sorted[lo] + (pos - (double) lo) * (sorted[hi] - sorted[lo]);
}

std::vector<BootstrapInterval> bayesian_bootstrap_dg(const std::vector<BlockHistograms> &blocks, const Matrix &u, const Vec &q, const Vec &q_folds, int n_boot, unsigned long long seed, const Vec *f0, int threads) {
	const size_t K = blocks.size(), B = u.cols, nq = q_folds.size();
	Matrix base(K, B);
	for(size_t k = 0; k < K; k++) {
		for(size_t j = 0; j < blocks[k].hist.rows; j++) {
			for(size_t b = 0; b < B; b++) {
				base(k, b) += blocks[k].hist(j, b);
			}
		}
	}
	const WhamResult ref = wham(base, u, nullptr, f0);
	std::vector<Vec> draws(nq, Vec((size_t) n_boot, NAN));
	// one task per draw; the random stream depends only on (seed, draw) so the result is thread-count independent
	parallel_for((size_t) n_boot, threads, [&](size_t d0, size_t d1) {
		for(size_t d = d0; d < d1; d++) {
			std::mt19937_64 rng(seed * 1000003ULL + d);
			std::exponential_distribution<double> expo(1.);
			Matrix counts(K, B);
			for(size_t k = 0; k < K; k++) {
				const size_t nb = blocks[k].hist.rows;
				Vec wts(nb);
				double s = 0.;
				for(size_t j = 0; j < nb; j++) {
					wts[j] = expo(rng); // Dirichlet(1,...,1) = normalised exponentials
					s += wts[j];
				}
				for(size_t j = 0; j < nb; j++) {
					const double wj = wts[j] / s * (double) nb;
					for(size_t b = 0; b < B; b++) {
						counts(k, b) += wj * blocks[k].hist(j, b);
					}
				}
			}
			const WhamResult r = wham(counts, u, nullptr, &ref.f);
			for(size_t i = 0; i < nq; i++) {
				double v;
				if(delta_g(r.p, q, q_folds[i], v)) {
					draws[i][d] = v;
				}
			}
		}
	});
	std::vector<BootstrapInterval> out(nq);
	for(size_t i = 0; i < nq; i++) {
		Vec dd;
		for(size_t d = 0; d < (size_t) n_boot; d++) {
			if(!std::isnan(draws[i][d])) {
				dd.push_back(draws[i][d]);
			}
		}
		out[i].n_defined = (int) dd.size();
		out[i].frac_undefined = 1. - (double) dd.size() / (double) n_boot;
		if(dd.size() >= 20) {
			std::sort(dd.begin(), dd.end());
			out[i].valid = true;
			out[i].lo = percentile_sorted(dd, 2.5);
			out[i].hi = percentile_sorted(dd, 97.5);
			out[i].width = out[i].hi - out[i].lo;
			out[i].median = percentile_sorted(dd, 50.);
		}
	}
	return out;
}

double profile_max_difference(const Vec &p1, const Vec &p2, const std::vector<bool> &mask) {
	Vec a, b;
	for(size_t i = 0; i < p1.size(); i++) {
		if(mask[i]) {
			a.push_back(p1[i]);
			b.push_back(p2[i]);
		}
	}
	size_t good = 0;
	for(size_t i = 0; i < a.size(); i++) {
		good += (a[i] > 0. && b[i] > 0.);
	}
	if(good < 2 || good != a.size()) {
		return good != a.size() ? INFINITY : NAN;
	}
	double sa = 0., sb = 0.;
	for(size_t i = 0; i < a.size(); i++) {
		sa += a[i];
		sb += b[i];
	}
	double m = 0.;
	for(size_t i = 0; i < a.size(); i++) {
		m = std::max(m, std::fabs(std::log(a[i] / sa) - std::log(b[i] / sb)));
	}
	return m;
}

}
