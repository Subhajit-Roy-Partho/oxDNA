/*
 * util.cpp - see util.h.
 */
#include "util.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <numeric>
#include <cstdarg>
#include <cstdio>
#include <thread>

namespace oxdiag {

void diag_error(const char *fmt, ...) {
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
	std::vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	throw DiagError(buf);
}

// ---------------------------------------------------------------- FFT
// Twiddle tables exp(-2 pi i k / n), k < n/2, one per transform size, computed once per thread from exact angles.
static const std::vector<std::complex<double> > &twiddles(size_t n) {
	static thread_local std::map<size_t, std::vector<std::complex<double> > > cache;
	std::vector<std::complex<double> > &t = cache[n];
	if(t.empty()) {
		t.resize(std::max<size_t>(n / 2, 1));
		for(size_t k = 0; k < n / 2; k++) {
			const double ang = -2. * M_PI * (double) k / (double) n;
			t[k] = std::complex<double>(std::cos(ang), std::sin(ang));
		}
	}
	return t;
}

// Iterative radix-2 Cooley-Tukey (forward transform) on a power-of-two length.
static void fft(std::vector<std::complex<double> > &a) {
	const size_t n = a.size();
	for(size_t i = 1, j = 0; i < n; i++) {
		size_t bit = n >> 1;
		for(; j & bit; bit >>= 1) {
			j ^= bit;
		}
		j ^= bit;
		if(i < j) {
			std::swap(a[i], a[j]);
		}
	}
	const std::vector<std::complex<double> > &w = twiddles(n);
	for(size_t len = 2; len <= n; len <<= 1) {
		const size_t step = n / len;
		for(size_t i = 0; i < n; i += len) {
			for(size_t k = 0; k < len / 2; k++) {
				// complex multiply written out: std::complex operator* is slow without -ffast-math (NaN checks)
				const double wr = w[k * step].real(), wi = w[k * step].imag();
				const double xr = a[i + k + len / 2].real(), xi = a[i + k + len / 2].imag();
				const double vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
				const double ur = a[i + k].real(), ui = a[i + k].imag();
				a[i + k] = std::complex<double>(ur + vr, ui + vi);
				a[i + k + len / 2] = std::complex<double>(ur - vr, ui - vi);
			}
		}
	}
}

/// Forward DFT of a real sequence of power-of-two length N, returning bins 0..N/2.  The sequence is packed into
/// N/2 complex numbers z_j = x_{2j} + i x_{2j+1}; one complex FFT of length N/2 plus an O(N) untangling step gives the
/// transform, i.e. half the work of a complex FFT of length N.
static std::vector<std::complex<double> > real_fft(const std::vector<double> &x) {
	const size_t N = x.size(), M = N / 2;
	std::vector<std::complex<double> > z(M);
	for(size_t j = 0; j < M; j++) {
		z[j] = std::complex<double>(x[2 * j], x[2 * j + 1]);
	}
	fft(z);
	const std::vector<std::complex<double> > &w = twiddles(N);
	std::vector<std::complex<double> > X(M + 1);
	for(size_t k = 0; k <= M; k++) {
		const std::complex<double> zk = z[k % M], zc = std::conj(z[(M - k) % M]);
		const double er = 0.5 * (zk.real() + zc.real()), ei = 0.5 * (zk.imag() + zc.imag()); // even part
		const double dr = 0.5 * (zk.real() - zc.real()), di = 0.5 * (zk.imag() - zc.imag());
		const double orr = di, oi = -dr;                                                      // odd part = -i (zk - zc) / 2
		const double wr = k < M ? w[k].real() : -1., wi = k < M ? w[k].imag() : 0.;
		X[k] = std::complex<double>(er + orr * wr - oi * wi, ei + orr * wi + oi * wr);
	}
	return X;
}

Vec autocorrelation(const Vec &x, size_t max_lag) {
	const size_t n = x.size();
	const size_t n_out = std::min(n, max_lag == (size_t) -1 ? n : max_lag + 1);
	Vec out(n_out, 0.);
	if(n == 0) {
		return out;
	}
	const double m = mean(x);
	// zero padding to >= n + max_lag removes the circular wrap-around for all lags <= max_lag
	const size_t need = max_lag == (size_t) -1 ? 2 * n : n + std::min(max_lag, n);
	size_t size = 2;
	while(size < need) {
		size <<= 1;
	}
	std::vector<double> a(size, 0.);
	for(size_t i = 0; i < n; i++) {
		a[i] = x[i] - m;
	}
	// power spectrum P_k = |X_k|^2 (real and even), then the autocovariance is its (real, even) transform / N
	const std::vector<std::complex<double> > X = real_fft(a);
	std::vector<double> p(size);
	for(size_t k = 0; k <= size / 2; k++) {
		p[k] = std::norm(X[k]);
		if(k > 0 && k < size / 2) {
			p[size - k] = p[k];
		}
	}
	const std::vector<std::complex<double> > C = real_fft(p);
	const double c0 = C[0].real();
	if(!(c0 > 0.)) {
		out[0] = 1.;
		return out;
	}
	for(size_t i = 0; i < n_out; i++) {
		out[i] = C[i].real() / c0;
	}
	return out;
}

// ---------------------------------------------------------------- normal quantile (AS241, PPND16)
double normal_quantile(double p) {
	if(p <= 0.) {
		return -INFINITY;
	}
	if(p >= 1.) {
		return INFINITY;
	}
	const double q = p - 0.5;
	double r, val;
	if(std::fabs(q) <= 0.425) {
		r = 0.180625 - q * q;
		val = q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r + 133.14166789178437745) * r + 3.387132872796366608) /
				(((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r + 42.313330701600911252) * r + 1.);
		return val;
	}
	r = q < 0. ? p : 1. - p;
	r = std::sqrt(-std::log(r));
	if(r <= 5.) {
		r -= 1.6;
		val = (((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r + 0.24178072517745061177) * r + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r + 4.6303378461565452959) * r + 1.42343711074968357734) /
				(((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r + 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r + 2.05319162663775882187) * r + 1.);
	}
	else {
		r -= 5.;
		val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r + 0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r + 5.4637849111641143699) * r + 6.6579046435011037772) /
				(((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r + 0.59983220655588793769) * r + 1.);
	}
	return q < 0. ? -val : val;
}

// ---------------------------------------------------------------- chi-square survival
// Regularised upper incomplete gamma Q(a, x) by series (x < a + 1) or Lentz continued fraction (Numerical Recipes).
static double gamma_q(double a, double x) {
	if(x <= 0.) {
		return 1.;
	}
	const double gln = std::lgamma(a);
	if(x < a + 1.) {
		double ap = a, sum = 1. / a, del = sum;
		for(int n = 0; n < 10000; n++) {
			ap += 1.;
			del *= x / ap;
			sum += del;
			if(std::fabs(del) < std::fabs(sum) * 1e-16) {
				break;
			}
		}
		return 1. - sum * std::exp(-x + a * std::log(x) - gln);
	}
	const double tiny = 1e-300;
	double b = x + 1. - a, c = 1. / tiny, d = 1. / b, h = d;
	for(int i = 1; i < 10000; i++) {
		const double an = -i * (i - a);
		b += 2.;
		d = an * d + b;
		if(std::fabs(d) < tiny) {
			d = tiny;
		}
		c = b + an / c;
		if(std::fabs(c) < tiny) {
			c = tiny;
		}
		d = 1. / d;
		const double del = d * c;
		h *= del;
		if(std::fabs(del - 1.) < 1e-16) {
			break;
		}
	}
	return std::exp(-x + a * std::log(x) - gln) * h;
}

double chi2_survival(double x, double dof) {
	if(dof <= 0.) {
		return NAN;
	}
	return gamma_q(0.5 * dof, 0.5 * x);
}

// ---------------------------------------------------------------- small statistics helpers
Vec rank_average(const Vec &x) {
	const size_t n = x.size();
	std::vector<size_t> idx(n);
	std::iota(idx.begin(), idx.end(), 0);
	std::sort(idx.begin(), idx.end(), [&x](size_t a, size_t b) { return x[a] < x[b]; });
	Vec r(n);
	for(size_t i = 0; i < n;) {
		size_t j = i;
		while(j + 1 < n && x[idx[j + 1]] == x[idx[i]]) {
			j++;
		}
		const double avg = 0.5 * ((double) i + (double) j) + 1.;
		for(size_t k = i; k <= j; k++) {
			r[idx[k]] = avg;
		}
		i = j + 1;
	}
	return r;
}

double logsumexp(const double *a, size_t n) {
	double m = -INFINITY;
	for(size_t i = 0; i < n; i++) {
		m = std::max(m, a[i]);
	}
	if(!std::isfinite(m)) {
		return m;
	}
	double s = 0.;
	for(size_t i = 0; i < n; i++) {
		s += std::exp(a[i] - m);
	}
	return m + std::log(s);
}

double mean(const Vec &x) {
	if(x.empty()) {
		return NAN;
	}
	double s = 0.;
	for(size_t i = 0; i < x.size(); i++) {
		s += x[i];
	}
	return s / (double) x.size();
}

double variance(const Vec &x, int ddof) {
	const size_t n = x.size();
	if((int) n <= ddof) {
		return NAN;
	}
	const double m = mean(x);
	double s = 0.;
	for(size_t i = 0; i < n; i++) {
		s += (x[i] - m) * (x[i] - m);
	}
	return s / (double) (n - ddof);
}

double median(Vec x) {
	if(x.empty()) {
		return NAN;
	}
	std::sort(x.begin(), x.end());
	const size_t n = x.size();
	return n % 2 ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]);
}

// ---------------------------------------------------------------- dense linear algebra
bool solve_linear(Matrix A, Vec b, Vec &x) {
	const size_t n = A.rows;
	for(size_t col = 0; col < n; col++) {
		size_t piv = col;
		for(size_t r = col + 1; r < n; r++) {
			if(std::fabs(A(r, col)) > std::fabs(A(piv, col))) {
				piv = r;
			}
		}
		if(std::fabs(A(piv, col)) < 1e-300) {
			return false;
		}
		if(piv != col) {
			for(size_t c = 0; c < n; c++) {
				std::swap(A(piv, c), A(col, c));
			}
			std::swap(b[piv], b[col]);
		}
		for(size_t r = col + 1; r < n; r++) {
			const double f = A(r, col) / A(col, col);
			if(f == 0.) {
				continue;
			}
			for(size_t c = col; c < n; c++) {
				A(r, c) -= f * A(col, c);
			}
			b[r] -= f * b[col];
		}
	}
	x.assign(n, 0.);
	for(size_t i = n; i-- > 0;) {
		double s = b[i];
		for(size_t c = i + 1; c < n; c++) {
			s -= A(i, c) * x[c];
		}
		x[i] = s / A(i, i);
	}
	return true;
}

Vec symmetric_eigenvalues(Matrix A) {
	const size_t n = A.rows;
	for(int sweep = 0; sweep < 100; sweep++) {
		double off = 0.;
		for(size_t i = 0; i < n; i++) {
			for(size_t j = i + 1; j < n; j++) {
				off += A(i, j) * A(i, j);
			}
		}
		if(off < 1e-30) {
			break;
		}
		for(size_t p = 0; p < n; p++) {
			for(size_t q = p + 1; q < n; q++) {
				if(std::fabs(A(p, q)) < 1e-300) {
					continue;
				}
				const double theta = (A(q, q) - A(p, p)) / (2. * A(p, q));
				const double t = (theta >= 0. ? 1. : -1.) / (std::fabs(theta) + std::sqrt(theta * theta + 1.));
				const double c = 1. / std::sqrt(t * t + 1.), s = t * c;
				for(size_t k = 0; k < n; k++) {
					const double akp = A(k, p), akq = A(k, q);
					A(k, p) = c * akp - s * akq;
					A(k, q) = s * akp + c * akq;
				}
				for(size_t k = 0; k < n; k++) {
					const double apk = A(p, k), aqk = A(q, k);
					A(p, k) = c * apk - s * aqk;
					A(q, k) = s * apk + c * aqk;
				}
			}
		}
	}
	Vec ev(n);
	for(size_t i = 0; i < n; i++) {
		ev[i] = A(i, i);
	}
	std::sort(ev.begin(), ev.end());
	return ev;
}

// ---------------------------------------------------------------- threads
int hardware_threads() {
	const unsigned h = std::thread::hardware_concurrency();
	return h ? (int) h : 1;
}

void parallel_for(size_t n, int threads, const std::function<void(size_t, size_t)> &fn) {
	if(n == 0) {
		return;
	}
	const size_t nt = (size_t) std::max(1, std::min<int>(threads, (int) n));
	if(nt == 1) {
		fn(0, n);
		return;
	}
	std::vector<std::thread> pool;
	const size_t chunk = (n + nt - 1) / nt;
	for(size_t t = 0; t < nt; t++) {
		const size_t b = t * chunk, e = std::min(n, b + chunk);
		if(b >= e) {
			break;
		}
		pool.emplace_back([&fn, b, e]() { fn(b, e); });
	}
	for(size_t t = 0; t < pool.size(); t++) {
		pool[t].join();
	}
}

}
