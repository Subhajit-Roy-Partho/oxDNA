/*
 * markov.cpp - see markov.h.
 */
#include "markov.h"

#include <algorithm>
#include <cmath>

namespace oxdiag {

Matrix count_matrix(const std::vector<DTraj> &trajs, size_t lag, size_t n_states, bool sliding) {
	Matrix C(n_states, n_states);
	for(size_t t = 0; t < trajs.size(); t++) {
		const DTraj &d = trajs[t];
		if(d.size() <= lag) {
			continue;
		}
		const size_t stride = sliding ? 1 : lag;
		for(size_t i = 0; i + lag < d.size(); i += stride) {
			C((size_t) d[i], (size_t) d[i + lag]) += 1.;
		}
	}
	return C;
}

Matrix row_stochastic(const Matrix &C) {
	Matrix T(C.rows, C.cols);
	for(size_t i = 0; i < C.rows; i++) {
		double s = 0.;
		for(size_t j = 0; j < C.cols; j++) {
			s += C(i, j);
		}
		for(size_t j = 0; j < C.cols; j++) {
			T(i, j) = s > 0. ? C(i, j) / s : 0.;
		}
	}
	return T;
}

Matrix matrix_power(const Matrix &T, int k) {
	const size_t n = T.rows;
	Matrix R(n, n);
	for(size_t i = 0; i < n; i++) {
		R(i, i) = 1.;
	}
	for(int e = 0; e < k; e++) {
		Matrix N(n, n);
		for(size_t i = 0; i < n; i++) {
			for(size_t m = 0; m < n; m++) {
				for(size_t j = 0; j < n; j++) {
					N(i, j) += R(i, m) * T(m, j);
				}
			}
		}
		R = N;
	}
	return R;
}

Vec stationary_distribution(const Matrix &T) {
	// power iteration on the left eigenvector (adequate for the small, ergodic chains used as controls)
	const size_t n = T.rows;
	Vec p(n, 1. / (double) n);
	for(int it = 0; it < 200000; it++) {
		Vec q(n, 0.);
		for(size_t i = 0; i < n; i++) {
			for(size_t j = 0; j < n; j++) {
				q[j] += p[i] * T(i, j);
			}
		}
		double d = 0.;
		for(size_t j = 0; j < n; j++) {
			d = std::max(d, std::fabs(q[j] - p[j]));
		}
		p = q;
		if(d < 1e-15) {
			break;
		}
	}
	return p;
}

DetailedBalance detailed_balance_residual(const Matrix &C, double p_flag) {
	DetailedBalance r;
	double abs_sum = 0., tot_sum = 0., zmax = 0.;
	for(size_t i = 0; i < C.rows; i++) {
		for(size_t j = i + 1; j < C.cols; j++) {
			const double a = C(i, j), b = C(j, i), tot = a + b;
			tot_sum += tot;
			abs_sum += std::fabs(a - b);
			if(tot > 0.) {
				r.chi2 += (a - b) * (a - b) / tot;
				r.dof++;
				zmax = std::max(zmax, std::fabs(a - b) / std::sqrt(tot));
			}
		}
	}
	if(r.dof > 0) {
		r.pvalue = chi2_survival(r.chi2, r.dof);
		r.max_abs_z = zmax;
		r.violated = r.pvalue < p_flag;
	}
	r.relative_residual = tot_sum > 0. ? abs_sum / tot_sum : NAN;
	return r;
}

ChapmanKolmogorov chapman_kolmogorov(const std::vector<DTraj> &trajs, size_t lag, size_t n_states, const std::vector<int> &ks, double z_max, double min_count) {
	ChapmanKolmogorov r;
	const Matrix T1 = row_stochastic(count_matrix(trajs, lag, n_states));
	for(size_t ik = 0; ik < ks.size(); ik++) {
		const int k = ks[ik];
		const Matrix Ck = count_matrix(trajs, (size_t) k * lag, n_states);
		const Matrix Tk = row_stochastic(Ck);
		const Matrix Tp = matrix_power(T1, k);
		double zmax = 0., dmax = 0.;
		for(size_t i = 0; i < n_states; i++) {
			double n_row = 0.;
			for(size_t j = 0; j < n_states; j++) {
				n_row += Ck(i, j);
			}
			for(size_t j = 0; j < n_states; j++) {
				dmax = std::max(dmax, std::fabs(Tk(i, j) - Tp(i, j)));
				if(n_row >= min_count) {
					const double var = std::max(Tp(i, j) * (1. - Tp(i, j)), 1e-12) / n_row;
					zmax = std::max(zmax, std::fabs((Tk(i, j) - Tp(i, j)) / std::sqrt(var)));
				}
			}
		}
		r.max_abs_z_per_k.push_back(zmax);
		r.max_abs_diff_per_k.push_back(dmax);
		r.max_abs_z = std::max(r.max_abs_z, zmax);
	}
	r.passed = r.max_abs_z <= z_max;
	return r;
}

}
