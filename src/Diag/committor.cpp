/*
 * committor.cpp - see committor.h.
 *
 * The Peters-Trout model pB = (1 + tanh(eta)) / 2 equals the logistic function of 2 eta, so the maximum-likelihood
 * fit is an ordinary binomial logistic regression, solved here by Newton iterations (IRLS) with step halving.
 */
#include "committor.h"

#include <algorithm>
#include <cmath>

namespace oxdiag {

static Vec broadcast_n(const Vec &k, const Vec &n) {
	return n.size() == 1 ? Vec(k.size(), n[0]) : n;
}

double committor_excess_variance(const Vec &k, const Vec &n_in) {
	const Vec n = broadcast_n(k, n_in);
	Vec pb(k.size());
	double noise = 0.;
	for(size_t i = 0; i < k.size(); i++) {
		pb[i] = k[i] / n[i];
		noise += pb[i] * (1. - pb[i]) / std::max(n[i] - 1., 1.);
	}
	noise /= (double) k.size();
	return k.size() > 1 ? variance(pb, 1) - noise : NAN;
}

CommittorTest committor_ts_slice_test(const Vec &k, const Vec &n_in, double mean_tol, double var_max, double min_shots) {
	const Vec n = broadcast_n(k, n_in);
	CommittorTest t;
	t.mode = "ts_slice";
	Vec pb(k.size());
	double nmin = INFINITY;
	int extreme = 0;
	for(size_t i = 0; i < k.size(); i++) {
		pb[i] = k[i] / n[i];
		nmin = std::min(nmin, n[i]);
		extreme += (pb[i] < 0.1 || pb[i] > 0.9);
	}
	t.mean = mean(pb);
	t.true_variance = committor_excess_variance(k, n);
	t.min_shots = (int) nmin;
	t.shots_ok = nmin >= min_shots;
	t.n_configs = (int) k.size();
	t.fraction_extreme = (double) extreme / (double) k.size();
	t.adequate = std::fabs(t.mean - 0.5) <= mean_tol && t.true_variance <= var_max && t.shots_ok;
	return t;
}

CommittorTest committor_flatness_test(const Vec &k, const Vec &n_in, int n_bins, double p_min, double min_shots) {
	const Vec n = broadcast_n(k, n_in);
	CommittorTest t;
	t.mode = "flat";
	t.chi2 = 0.;
	t.histogram.assign(n_bins, 0.);
	double nmin = INFINITY;
	for(size_t i = 0; i < k.size(); i++) {
		// bin from the integer counts, floor(k n_bins / n): exact multiples of the bin width fall in the bin they belong to
		int b = (int) std::floor(k[i] * n_bins / n[i]);
		b = std::min(std::max(b, 0), n_bins - 1); // the last bin is closed
		t.histogram[b] += 1.;
		nmin = std::min(nmin, n[i]);
	}
	const double expected = (double) k.size() / n_bins;
	for(int b = 0; b < n_bins; b++) {
		t.chi2 += (t.histogram[b] - expected) * (t.histogram[b] - expected) / expected;
	}
	t.pvalue = chi2_survival(t.chi2, n_bins - 1);
	t.min_shots = (int) nmin;
	t.shots_ok = nmin >= min_shots;
	t.n_configs = (int) k.size();
	t.adequate = t.pvalue >= p_min && t.shots_ok;
	return t;
}

/// Negative log-likelihood of the binomial logistic model; returns it and fills a (m parameters) by IRLS.
static double fit_logistic(const Matrix &Q, const std::vector<size_t> &cols, const Vec &k, const Vec &n) {
	const size_t N = k.size(), m = 1 + cols.size();
	// standardise the candidate coordinates as the reference does (the fitted optimum value is invariant)
	Matrix X(N, m);
	for(size_t i = 0; i < N; i++) {
		X(i, 0) = 1.;
	}
	for(size_t c = 0; c < cols.size(); c++) {
		Vec col(N);
		for(size_t i = 0; i < N; i++) {
			col[i] = Q(i, cols[c]);
		}
		const double mu = mean(col);
		double sd = std::sqrt(variance(col, 0));
		if(!(sd > 0.)) {
			sd = 1.;
		}
		for(size_t i = 0; i < N; i++) {
			X(i, c + 1) = (col[i] - mu) / sd;
		}
	}
	Vec beta(m, 0.);
	auto nll = [&](const Vec &b) {
		double s = 0.;
		for(size_t i = 0; i < N; i++) {
			double eta = 0.;
			for(size_t j = 0; j < m; j++) {
				eta += X(i, j) * b[j];
			}
			double p = 1. / (1. + std::exp(-eta));
			p = std::min(std::max(p, 1e-12), 1. - 1e-12);
			s -= k[i] * std::log(p) + (n[i] - k[i]) * std::log1p(-p);
		}
		return s;
	};
	double cur = nll(beta);
	for(int it = 0; it < 100; it++) {
		Vec g(m, 0.);
		Matrix H(m, m);
		for(size_t i = 0; i < N; i++) {
			double eta = 0.;
			for(size_t j = 0; j < m; j++) {
				eta += X(i, j) * beta[j];
			}
			const double p = 1. / (1. + std::exp(-eta));
			const double wgt = n[i] * p * (1. - p) + 1e-12;
			for(size_t j = 0; j < m; j++) {
				g[j] += X(i, j) * (k[i] - n[i] * p);
				for(size_t l = 0; l < m; l++) {
					H(j, l) += wgt * X(i, j) * X(i, l);
				}
			}
		}
		Vec step;
		for(size_t j = 0; j < m; j++) {
			H(j, j) += 1e-10;
		}
		if(!solve_linear(H, g, step)) {
			break;
		}
		double t = 1.;
		bool ok = false;
		for(int ls = 0; ls < 40; ls++) {
			Vec nb = beta;
			for(size_t j = 0; j < m; j++) {
				nb[j] += t * step[j];
			}
			const double v = nll(nb);
			if(v <= cur + 1e-14 * std::fabs(cur)) {
				const double dv = cur - v;
				beta = nb;
				cur = v;
				ok = true;
				if(dv < 1e-12 * (1. + std::fabs(cur))) {
					it = 1000;
				}
				break;
			}
			t *= 0.5;
		}
		if(!ok) {
			break;
		}
	}
	return cur;
}

BicScreening bic_screening(const Matrix &cand, const Vec &k, const Vec &n_in, const std::vector<std::string> &names, int max_size, double delta_bic_min) {
	const Vec n = broadcast_n(k, n_in);
	double n_total = 0.;
	for(size_t i = 0; i < n.size(); i++) {
		n_total += n[i];
	}
	const size_t ncv = cand.cols;
	BicScreening s;
	// enumerate all subsets of size 0..max_size in lexicographic order
	std::vector<size_t> idx;
	for(int size = 0; size <= std::min<int>(max_size, (int) ncv); size++) {
		idx.assign((size_t) size, 0);
		for(int i = 0; i < size; i++) {
			idx[(size_t) i] = (size_t) i;
		}
		while(true) {
			BicRow row;
			for(size_t i = 0; i < idx.size(); i++) {
				row.subset.push_back(names[idx[i]]);
			}
			row.n_params = 1 + size;
			row.neg_loglik = fit_logistic(cand, idx, k, n);
			row.bic = 2. * row.neg_loglik + row.n_params * std::log(n_total);
			s.table.push_back(row);
			int pos = size - 1;
			while(pos >= 0 && idx[(size_t) pos] == ncv - (size_t) size + (size_t) pos) {
				pos--;
			}
			if(pos < 0) {
				break;
			}
			idx[(size_t) pos]++;
			for(size_t i = (size_t) pos + 1; i < (size_t) size; i++) {
				idx[i] = idx[i - 1] + 1;
			}
		}
	}
	std::stable_sort(s.table.begin(), s.table.end(), [](const BicRow &a, const BicRow &b) { return a.bic < b.bic; });
	for(size_t i = 0; i < s.table.size(); i++) {
		if(s.table[i].subset.empty()) {
			s.null_bic = s.table[i].bic;
		}
	}
	s.best = s.table.front();
	s.delta_bic_vs_null = s.null_bic - s.best.bic;
	s.informative = s.delta_bic_vs_null >= delta_bic_min && !s.best.subset.empty();
	return s;
}

bool coordinate_adequate(const std::vector<std::string> &used, const BicScreening &s) {
	if(!s.informative) {
		return false;
	}
	for(size_t i = 0; i < used.size(); i++) {
		if(std::find(s.best.subset.begin(), s.best.subset.end(), used[i]) == s.best.subset.end()) {
			return false;
		}
	}
	return true;
}

}
