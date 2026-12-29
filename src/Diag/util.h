/*
 * util.h - numerical helpers shared by the oxDNA_diag tool (no dependency on the rest of oxDNA).
 *
 * Contents: a dense row-major Matrix, FFT-based autocorrelation, the inverse normal CDF (Wichura AS241), the
 * chi-square survival function (regularised incomplete gamma), small dense linear algebra (Gaussian elimination,
 * Jacobi eigenvalues of a symmetric matrix), rank with ties, logsumexp, and a parallel_for built on std::thread.
 * Every routine mirrors what numpy/scipy provide in the Python reference implementation (utils/enh_diag).
 */
#ifndef OXDIAG_UTIL_H_
#define OXDIAG_UTIL_H_

#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxdiag {

typedef std::vector<double> Vec;

/// Error thrown for bad input or data files (the tool prints its message and exits with a non-zero status).
struct DiagError : public std::runtime_error {
	explicit DiagError(const std::string &m) : std::runtime_error(m) {}
};
/// printf-style DiagError.
void diag_error(const char *fmt, ...);

/// Dense row-major matrix; kept deliberately simple (the problems here have at most a few hundred rows).
struct Matrix {
	size_t rows = 0, cols = 0;
	std::vector<double> data;

	Matrix() {}
	Matrix(size_t r, size_t c, double v = 0.) : rows(r), cols(c), data(r * c, v) {}
	double &operator()(size_t i, size_t j) { return data[i * cols + j]; }
	double operator()(size_t i, size_t j) const { return data[i * cols + j]; }
	double *row(size_t i) { return &data[i * cols]; }
	const double *row(size_t i) const { return &data[i * cols]; }
};

/// Normalised autocorrelation rho(0..n-1) (biased estimator) by FFT; a constant series gives [1, 0, 0, ...].
/// With `max_lag`, only lags 0..max_lag are returned and the FFT is padded just enough for them (about half the work).
Vec autocorrelation(const Vec &x, size_t max_lag = (size_t) -1);

/// Inverse of the standard normal CDF (Wichura, algorithm AS241, about 1e-16 accurate).
double normal_quantile(double p);

/// P(X > x) for X ~ chi-square with `dof` degrees of freedom.
double chi2_survival(double x, double dof);

/// Average ranks (1-based, ties share the mean rank), like scipy.stats.rankdata(method="average").
Vec rank_average(const Vec &x);

double logsumexp(const double *a, size_t n);

double mean(const Vec &x);
/// Sample variance with `ddof` delta degrees of freedom.
double variance(const Vec &x, int ddof);
double median(Vec x);

/// Solve A x = b by Gaussian elimination with partial pivoting; returns false if A is numerically singular.
bool solve_linear(Matrix A, Vec b, Vec &x);

/// Eigenvalues of a symmetric matrix (cyclic Jacobi), ascending.
Vec symmetric_eigenvalues(Matrix A);

/// Run fn(begin, end) on contiguous chunks of [0, n) with up to `threads` std::threads (threads <= 1: serial).
void parallel_for(size_t n, int threads, const std::function<void(size_t, size_t)> &fn);

/// Number of hardware threads (at least 1).
int hardware_threads();

}

#endif
