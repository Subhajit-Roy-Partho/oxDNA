/*
 * toy.cpp - see toy.h.
 */
#include "toy.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace oxdiag {

namespace {

typedef std::mt19937_64 Rng;

double uniform01(Rng &g) {
	return std::uniform_real_distribution<double>(0., 1.)(g);
}

/// Cumulative trapezoid integral on a uniform grid [lo, hi] with n points.
Vec cumulative_trapezoid(const Vec &f, double dx) {
	Vec c(f.size(), 0.);
	for(size_t i = 1; i < f.size(); i++) {
		c[i] = c[i - 1] + 0.5 * dx * (f[i] + f[i - 1]);
	}
	return c;
}

double interp(double x, double lo, double dx, const Vec &y) {
	double pos = (x - lo) / dx;
	pos = std::min(std::max(pos, 0.), (double) (y.size() - 1));
	const size_t i = std::min<size_t>((size_t) pos, y.size() - 2);
	return y[i] + (pos - (double) i) * (y[i + 1] - y[i]);
}

/// n_steps of Metropolis (Gaussian symmetric proposals) on V/kT + 0.5 kappa_i (x - c_i)^2 for every chain i.
void metropolis_steps(const DoubleWell &w, Vec &x, size_t n_steps, double step, Rng &rng, const Vec *kappa, const Vec *center) {
	std::normal_distribution<double> gauss(0., 1.);
	const size_t n = x.size();
	Vec e(n);
	auto energy = [&](size_t i, double xi) {
		return w.V(xi) / w.kT + (kappa ? 0.5 * (*kappa)[i] * (xi - (*center)[i]) * (xi - (*center)[i]) : 0.);
	};
	for(size_t i = 0; i < n; i++) {
		e[i] = energy(i, x[i]);
	}
	for(size_t s = 0; s < n_steps; s++) {
		for(size_t i = 0; i < n; i++) {
			const double y = x[i] + step * gauss(rng);
			const double ey = energy(i, y);
			if(uniform01(rng) < std::exp(std::min(0., e[i] - ey))) {
				x[i] = y;
				e[i] = ey;
			}
		}
	}
}

} // namespace

// ---------------------------------------------------------------- DoubleWell
Vec DoubleWell::p_bins(const Vec &edges) const {
	const int n = 40001;
	const double lo = edges.front(), hi = edges.back(), dx = (hi - lo) / (n - 1);
	Vec wgt(n);
	for(int i = 0; i < n; i++) {
		wgt[i] = std::exp(-V(lo + i * dx) / kT);
	}
	// normalisation on the full line (the tails beyond |x| = 2.6 are negligible)
	const int nf = 20001;
	const double flo = -2.6, fdx = 5.2 / (nf - 1);
	Vec wf(nf);
	for(int i = 0; i < nf; i++) {
		wf[i] = std::exp(-V(flo + i * fdx) / kT);
	}
	const double norm = cumulative_trapezoid(wf, fdx).back();
	for(int i = 0; i < n; i++) {
		wgt[i] /= norm;
	}
	const Vec cum = cumulative_trapezoid(wgt, dx);
	Vec p(edges.size() - 1);
	for(size_t i = 0; i + 1 < edges.size(); i++) {
		p[i] = interp(edges[i + 1], lo, dx, cum) - interp(edges[i], lo, dx, cum);
	}
	return p;
}

double DoubleWell::kramers_rate() const {
	const double va = 8. * v0, vb = 4. * v0, gamma = kT / D;
	return std::sqrt(va * vb) / (2. * M_PI * gamma) * std::exp(-v0 / kT);
}

double DoubleWell::mfpt(double x0, double x_target, double lo, int n) const {
	const double dx = (x_target - lo) / (n - 1);
	Vec ein(n);
	for(int i = 0; i < n; i++) {
		ein[i] = std::exp(-V(lo + i * dx) / kT);
	}
	const Vec inner = cumulative_trapezoid(ein, dx);
	Vec outer(n);
	for(int i = 0; i < n; i++) {
		outer[i] = std::exp(V(lo + i * dx) / kT) * inner[i];
	}
	const Vec cum = cumulative_trapezoid(outer, dx);
	return (cum.back() - interp(x0, lo, dx, cum)) / D;
}

double DoubleWell::committor_ab(double x, double lam_a, double lam_b) const {
	const int n = 20001;
	const double dx = (lam_b - lam_a) / (n - 1);
	Vec f(n);
	for(int i = 0; i < n; i++) {
		f[i] = std::exp(V(lam_a + i * dx) / kT);
	}
	const Vec c = cumulative_trapezoid(f, dx);
	return interp(x, lam_a, dx, c) / c.back();
}

// ---------------------------------------------------------------- samplers
Matrix metropolis_window(const DoubleWell &w, double center, double kappa, double x0, size_t n_blocks, size_t steps_per_block, unsigned long long seed, double step, size_t n_chains) {
	Rng rng(seed);
	Vec x(n_chains, x0), kap(n_chains, kappa), cen(n_chains, center);
	Matrix out(n_blocks, n_chains);
	for(size_t b = 0; b < n_blocks; b++) {
		metropolis_steps(w, x, steps_per_block, step, rng, &kap, &cen);
		for(size_t i = 0; i < n_chains; i++) {
			out(b, i) = x[i];
		}
	}
	return out;
}

Matrix block_filter_window(const DoubleWell &w, double center, double kappa, double x0, size_t n_blocks, size_t steps_per_block, unsigned long long seed, double step, size_t n_chains, double *block_acceptance) {
	Rng rng(seed);
	Vec x(n_chains, x0);
	Matrix out(n_blocks, n_chains);
	size_t acc = 0;
	for(size_t b = 0; b < n_blocks; b++) {
		Vec y = x;
		metropolis_steps(w, y, steps_per_block, step, rng, nullptr, nullptr); // unbiased kernel
		for(size_t i = 0; i < n_chains; i++) {
			const double lr = -0.5 * kappa * ((y[i] - center) * (y[i] - center) - (x[i] - center) * (x[i] - center));
			if(uniform01(rng) < std::exp(std::min(0., lr))) {
				x[i] = y[i];
				acc++;
			}
			out(b, i) = x[i];
		}
	}
	if(block_acceptance) {
		*block_acceptance = (double) acc / (double) (n_blocks * n_chains);
	}
	return out;
}

ExchangeLog window_exchange(const DoubleWell &w, const Vec &centers, double kappa, size_t n_blocks, size_t steps_per_block, unsigned long long seed, Kernel kernel, SwapRule rule, double x0, double step, int parity_start, Vec *swap_acceptance) {
	Rng rng(seed);
	const size_t K = centers.size();
	ExchangeLog log(n_blocks, K, parity_start);
	Vec x(K, x0);                // configuration of replica r
	std::vector<int> assign(K);  // assign[w] = replica in window w
	for(size_t k = 0; k < K; k++) {
		assign[k] = (int) k;
	}
	Vec att(K, 0.), acc(K, 0.);
	auto ubias = [&](size_t k, double z) { return 0.5 * kappa * (z - centers[k]) * (z - centers[k]); };
	for(size_t b = 0; b < n_blocks; b++) {
		Vec c_rep(K), k_rep(K, kappa);
		for(size_t k = 0; k < K; k++) {
			c_rep[(size_t) assign[k]] = centers[k];
		}
		if(kernel == Kernel::PER_MOVE) {
			metropolis_steps(w, x, steps_per_block, step, rng, &k_rep, &c_rep);
		}
		else {
			Vec y = x;
			metropolis_steps(w, y, steps_per_block, step, rng, nullptr, nullptr);
			for(size_t r = 0; r < K; r++) {
				const double lr = -0.5 * kappa * ((y[r] - c_rep[r]) * (y[r] - c_rep[r]) - (x[r] - c_rep[r]) * (x[r] - c_rep[r]));
				if(uniform01(rng) < std::exp(std::min(0., lr))) {
					x[r] = y[r];
				}
			}
		}
		for(size_t k = 0; k < K; k++) {
			log.x(b, k) = x[(size_t) assign[k]];
		}
		for(size_t k = (size_t) ((b + (size_t) parity_start) % 2); k + 1 < K; k += 2) {
			const int ra = assign[k], rb = assign[k + 1];
			const double xa = x[(size_t) ra], xb = x[(size_t) rb];
			double lr = -(ubias(k, xb) + ubias(k + 1, xa)) + (ubias(k, xa) + ubias(k + 1, xb));
			switch(rule) {
			case SwapRule::CORRECT: break;
			case SwapRule::ALWAYS: lr = 0.; break;
			case SwapRule::SIGN_FLIP: lr = -lr; break;
			case SwapRule::HALF: lr = -(ubias(k, xb) - ubias(k, xa)); break; // forgets the bias term of the upper window
			}
			att[k] += 1.;
			if(lr >= 0. || uniform01(rng) < std::exp(lr)) {
				std::swap(assign[k], assign[k + 1]);
				acc[k] += 1.;
			}
		}
		for(size_t k = 0; k < K; k++) {
			log.a(b, k) = assign[k];
		}
	}
	if(swap_acceptance) {
		swap_acceptance->assign(K - 1, NAN);
		for(size_t k = 0; k + 1 < K; k++) {
			if(att[k] > 0.) {
				(*swap_acceptance)[k] = acc[k] / att[k];
			}
		}
	}
	return log;
}

// ---------------------------------------------------------------- Markov chains
void birth_death_chain(size_t n, double rate, const Vec &bias, Matrix &T, Vec &pi) {
	pi.assign(n, 1.);
	if(!bias.empty()) {
		for(size_t i = 0; i < n; i++) {
			pi[i] = std::exp(bias[i]);
		}
	}
	double s = 0.;
	for(size_t i = 0; i < n; i++) {
		s += pi[i];
	}
	for(size_t i = 0; i < n; i++) {
		pi[i] /= s;
	}
	T = Matrix(n, n);
	for(size_t i = 0; i + 1 < n; i++) {
		T(i, i + 1) = rate * std::min(1., pi[i + 1] / pi[i]);
		T(i + 1, i) = rate * std::min(1., pi[i] / pi[i + 1]);
	}
	for(size_t i = 0; i < n; i++) {
		double r = 0.;
		for(size_t j = 0; j < n; j++) {
			r += T(i, j);
		}
		T(i, i) = 1. - r;
	}
}

void random_reversible_chain(size_t n, unsigned long long seed, Matrix &T, Vec &pi, double sparsity) {
	Rng rng(seed);
	Matrix W(n, n);
	for(size_t i = 0; i < n; i++) {
		for(size_t j = i; j < n; j++) {
			double v = uniform01(rng) < sparsity ? uniform01(rng) : 0.;
			if(j == (i + 1) % n || i == (j + 1) % n) {
				v += 0.1; // ring connectivity keeps the chain irreducible and gives it cycles
			}
			W(i, j) = W(j, i) = v;
		}
	}
	T = Matrix(n, n);
	pi.assign(n, 0.);
	double tot = 0.;
	for(size_t i = 0; i < n; i++) {
		W(i, i) += 0.5;
		double s = 0.;
		for(size_t j = 0; j < n; j++) {
			s += W(i, j);
		}
		pi[i] = s;
		tot += s;
		for(size_t j = 0; j < n; j++) {
			T(i, j) = W(i, j) / s;
		}
	}
	for(size_t i = 0; i < n; i++) {
		pi[i] /= tot;
	}
}

DTraj simulate_chain(const Matrix &T, size_t n_steps, unsigned long long seed, int x0) {
	Rng rng(seed);
	const size_t n = T.rows;
	DTraj x(n_steps);
	size_t s = (size_t) x0;
	for(size_t t = 0; t < n_steps; t++) {
		const double u = uniform01(rng);
		double c = 0.;
		size_t nxt = n - 1;
		for(size_t j = 0; j < n; j++) {
			c += T(s, j);
			if(u < c) {
				nxt = j;
				break;
			}
		}
		s = nxt;
		x[t] = (int) s;
	}
	return x;
}

DTraj lumped_non_markov_chain(size_t n_steps, unsigned long long seed, double eps, double to_trap, double trap_exit) {
	Matrix T(4, 4);
	T(0, 0) = 1. - to_trap - eps; T(0, 1) = to_trap; T(0, 2) = eps;                // A1 -> A1, A2, B1
	T(1, 0) = trap_exit;          T(1, 1) = 1. - trap_exit;                        // A2 -> A1 only
	T(2, 0) = eps; T(2, 2) = 1. - to_trap - eps; T(2, 3) = to_trap;                // B1 -> A1, B1, B2
	T(3, 2) = trap_exit;          T(3, 3) = 1. - trap_exit;                        // B2 -> B1 only
	DTraj h = simulate_chain(T, n_steps, seed);
	for(size_t i = 0; i < h.size(); i++) {
		h[i] = h[i] >= 2 ? 1 : 0; // observed process: A = {A1, A2}, B = {B1, B2}
	}
	return h;
}

Vec ar1_series(size_t n, double phi, unsigned long long seed, size_t burn) {
	Rng rng(seed);
	std::normal_distribution<double> gauss(0., 1.);
	Vec x(n + burn);
	x[0] = gauss(rng) / std::sqrt(1. - phi * phi);
	for(size_t i = 1; i < n + burn; i++) {
		x[i] = phi * x[i - 1] + gauss(rng);
	}
	return Vec(x.begin() + burn, x.end());
}

}
