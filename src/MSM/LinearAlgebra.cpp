/**
 * @file LinearAlgebra.cpp
 *
 * See LinearAlgebra.h. Jacobi method: repeatedly zero the largest-looking off-diagonal element
 * with a plane rotation; the sum of squared off-diagonal elements decreases monotonically and the
 * method converges quadratically at the end. We sweep over all pairs (cyclic Jacobi) and stop when
 * the off-diagonal norm is below 1e-14 of the matrix norm.
 */
#include "LinearAlgebra.h"

#include "../Utilities/oxDNAException.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace msm {

void symmetric_eigen(const Matrix &input, std::vector<double> &eigenvalues, Matrix &eigenvectors) {
	if(input.rows != input.cols) {
		throw oxDNAException("symmetric_eigen: matrix is not square (%d x %d)", input.rows, input.cols);
	}
	const int n = input.rows;
	Matrix a = input;
	for(int i = 0; i < n; i++) {
		for(int j = i + 1; j < n; j++) {
			double s = 0.5 * (a(i, j) + a(j, i));
			a(i, j) = a(j, i) = s;
		}
	}
	Matrix v(n, n, 0.);
	for(int i = 0; i < n; i++) {
		v(i, i) = 1.;
	}

	double total = 0.;
	for(double x : a.data) {
		total += x * x;
	}
	const double stop = 1e-28 * std::max(total, 1e-300);

	for(int sweep = 0; sweep < 100; sweep++) {
		double off = 0.;
		for(int p = 0; p < n; p++) {
			for(int q = p + 1; q < n; q++) {
				off += a(p, q) * a(p, q);
			}
		}
		if(off <= stop) {
			break;
		}
		for(int p = 0; p < n - 1; p++) {
			for(int q = p + 1; q < n; q++) {
				double apq = a(p, q);
				if(std::fabs(apq) < 1e-300) {
					continue;
				}
				// rotation angle that annihilates a(p, q): tan(2 phi) = 2 apq / (aqq - app)
				double theta = (a(q, q) - a(p, p)) / (2. * apq);
				double t = (theta >= 0. ? 1. : -1.) / (std::fabs(theta) + std::sqrt(theta * theta + 1.));
				double c = 1. / std::sqrt(t * t + 1.);
				double s = t * c;
				for(int k = 0; k < n; k++) {
					double akp = a(k, p);
					double akq = a(k, q);
					a(k, p) = c * akp - s * akq;
					a(k, q) = s * akp + c * akq;
				}
				for(int k = 0; k < n; k++) {
					double apk = a(p, k);
					double aqk = a(q, k);
					a(p, k) = c * apk - s * aqk;
					a(q, k) = s * apk + c * aqk;
				}
				for(int k = 0; k < n; k++) {
					double vkp = v(k, p);
					double vkq = v(k, q);
					v(k, p) = c * vkp - s * vkq;
					v(k, q) = s * vkp + c * vkq;
				}
			}
		}
	}

	std::vector<int> order(n);
	std::iota(order.begin(), order.end(), 0);
	std::sort(order.begin(), order.end(), [&a](int x, int y) { return a(x, x) > a(y, y); });
	eigenvalues.resize(n);
	eigenvectors = Matrix(n, n);
	for(int k = 0; k < n; k++) {
		eigenvalues[k] = a(order[k], order[k]);
		for(int i = 0; i < n; i++) {
			eigenvectors(i, k) = v(i, order[k]);
		}
	}
}

std::vector<double> solve_linear(Matrix a, std::vector<double> b) {
	const int n = a.rows;
	if(a.cols != n || (int) b.size() != n) {
		throw oxDNAException("solve_linear: dimension mismatch");
	}
	for(int col = 0; col < n; col++) {
		int pivot = col;
		for(int r = col + 1; r < n; r++) {
			if(std::fabs(a(r, col)) > std::fabs(a(pivot, col))) {
				pivot = r;
			}
		}
		if(std::fabs(a(pivot, col)) < 1e-300) {
			throw oxDNAException("solve_linear: singular matrix (column %d)", col);
		}
		if(pivot != col) {
			for(int k = 0; k < n; k++) {
				std::swap(a(pivot, k), a(col, k));
			}
			std::swap(b[pivot], b[col]);
		}
		for(int r = col + 1; r < n; r++) {
			double f = a(r, col) / a(col, col);
			if(f == 0.) {
				continue;
			}
			for(int k = col; k < n; k++) {
				a(r, k) -= f * a(col, k);
			}
			b[r] -= f * b[col];
		}
	}
	std::vector<double> x(n);
	for(int i = n - 1; i >= 0; i--) {
		double s = b[i];
		for(int k = i + 1; k < n; k++) {
			s -= a(i, k) * x[k];
		}
		x[i] = s / a(i, i);
	}
	return x;
}

}
