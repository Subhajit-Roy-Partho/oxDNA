/**
 * @file LinearAlgebra.h
 *
 * Small dense linear algebra for the MSM tools (oxDNA_msm). Matrices are row-major
 * std::vector<double>. Only what the MSM code needs is implemented, so that no external
 * library is required:
 *  - cyclic Jacobi eigen-solver for real symmetric matrices (robust, accurate to machine
 *    precision; O(n^3) per sweep, fine for the few hundred states of an MSM);
 *  - LU decomposition with partial pivoting for the linear systems of transition path theory.
 */
#ifndef MSM_LINEARALGEBRA_H_
#define MSM_LINEARALGEBRA_H_

#include <cstddef>
#include <vector>

namespace msm {

/// Dense row-major matrix.
struct Matrix {
	int rows = 0;
	int cols = 0;
	std::vector<double> data;

	Matrix() {}
	Matrix(int r, int c, double value = 0.) : rows(r), cols(c), data((size_t) r * c, value) {}

	double &operator()(int i, int j) { return data[(size_t) i * cols + j]; }
	double operator()(int i, int j) const { return data[(size_t) i * cols + j]; }
};

/**
 * @brief Eigen-decomposition of a real symmetric matrix by cyclic Jacobi rotations.
 *
 * @param a symmetric matrix (only checked for squareness; it is symmetrised internally)
 * @param eigenvalues output, sorted in DESCENDING order
 * @param eigenvectors output, column k is the unit eigenvector of eigenvalues[k]
 */
void symmetric_eigen(const Matrix &a, std::vector<double> &eigenvalues, Matrix &eigenvectors);

/**
 * @brief Solve A x = b by LU decomposition with partial pivoting. Throws oxDNAException if A is singular.
 */
std::vector<double> solve_linear(Matrix a, std::vector<double> b);

}

#endif /* MSM_LINEARALGEBRA_H_ */
