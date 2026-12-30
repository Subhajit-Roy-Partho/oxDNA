/**
 * @file SelfTest.cpp
 *
 * `oxDNA_msm --selftest`: known-answer tests of the C++ code, each with a negative control, mirroring
 * the Python tests of utils/enh_msm/tests (synthetic Markov chains with known T):
 *  - Jacobi eigen-solver and LU solver on small matrices with known answers
 *  - reversible MLE recovers pi and the eigenvalues of a metastable chain; exact on expected counts
 *  - implied timescales are flat in the lag for a Markov chain, not flat for a hidden-cycle chain
 *  - Chapman-Kolmogorov passes for the Markov chain and FAILS for the non-Markovian two-state chain at
 *    short lag (the wrong rule must be detected), and passes again at a long lag
 *  - transition path theory on a two-state chain (analytic rate)
 *  - stuck-data detection on disconnected basins; well-mixed data are accepted
 *  - k-means finds three separated blobs
 * Returns 0 if every check passes.
 */
#include "MSMTool.h"

#include "KMeans.h"
#include "Markov.h"
#include "TPT.h"
#include "Validation.h"

#include <cmath>
#include <iostream>
#include <random>

namespace msm {

namespace {

int failures = 0;

void check(bool ok, const std::string &what) {
	std::cout << (ok ? "PASS  " : "FAIL  ") << what << "\n";
	if(!ok) failures++;
}

std::vector<DTraj> sample_chain(const Matrix &t, int n_traj, int length, std::mt19937_64 &rng, int start = -1) {
	const int n = t.rows;
	std::uniform_real_distribution<double> u(0., 1.);
	std::vector<DTraj> out(n_traj, DTraj(length));
	for(int i = 0; i < n_traj; i++) {
		int x = start >= 0 ? start : (int) (u(rng) * n);
		out[i][0] = x;
		for(int k = 1; k < length; k++) {
			double r = u(rng), acc = 0.;
			int y = n - 1;
			for(int j = 0; j < n; j++) {
				acc += t(x, j);
				if(r <= acc) {
					y = j;
					break;
				}
			}
			x = y;
			out[i][k] = x;
		}
	}
	return out;
}

Matrix metastable_chain(std::vector<double> &pi) {
	double raw[5][5] = {{0.90, 0.08, 0.02, 0.00, 0.00}, {0.08, 0.89, 0.03, 0.00, 0.00}, {0.05, 0.08, 0.74, 0.08, 0.05}, {0.00, 0.00, 0.03, 0.88, 0.09}, {0.00, 0.00, 0.02, 0.10, 0.88}};
	Matrix t(5, 5);
	for(int i = 0; i < 5; i++) {
		double s = 0.;
		for(int j = 0; j < 5; j++) s += raw[i][j];
		for(int j = 0; j < 5; j++) t(i, j) = raw[i][j] / s;
	}
	// stationary distribution by power iteration, then symmetrise the flux (detailed balance)
	pi.assign(5, 0.2);
	for(int it = 0; it < 20000; it++) {
		std::vector<double> q(5, 0.);
		for(int i = 0; i < 5; i++) for(int j = 0; j < 5; j++) q[j] += pi[i] * t(i, j);
		pi = q;
	}
	Matrix r(5, 5);
	for(int i = 0; i < 5; i++) {
		double s = 0.;
		for(int j = 0; j < 5; j++) {
			r(i, j) = 0.5 * (pi[i] * t(i, j) + pi[j] * t(j, i));
			s += r(i, j);
		}
		for(int j = 0; j < 5; j++) r(i, j) /= s;
	}
	// stationary distribution of the reversible chain
	pi.assign(5, 0.2);
	for(int it = 0; it < 50000; it++) {
		std::vector<double> q(5, 0.);
		for(int i = 0; i < 5; i++) for(int j = 0; j < 5; j++) q[j] += pi[i] * r(i, j);
		pi = q;
	}
	return r;
}

// hidden 4-cycle A1 -> A2 -> B1 -> B2 -> A1 observed as A/B (non-Markovian at short lag)
std::vector<DTraj> hidden_cycle(int n_traj, int length, std::mt19937_64 &rng, double p_stay = 0.5) {
	Matrix t(4, 4);
	for(int i = 0; i < 4; i++) {
		t(i, i) = p_stay;
		t(i, (i + 1) % 4) = 1. - p_stay;
	}
	auto h = sample_chain(t, n_traj, length, rng);
	for(auto &tr : h) for(auto &x : tr) x /= 2;
	return h;
}

}

int run_selftest() {
	failures = 0;
	std::mt19937_64 rng(2026);

	// linear algebra
	{
		Matrix a(3, 3);
		double v[9] = {2, -1, 0, -1, 2, -1, 0, -1, 2};
		a.data.assign(v, v + 9);
		std::vector<double> w;
		Matrix vec;
		symmetric_eigen(a, w, vec);
		double s2 = std::sqrt(2.);
		check(std::fabs(w[0] - (2 + s2)) < 1e-12 && std::fabs(w[1] - 2.) < 1e-12 && std::fabs(w[2] - (2 - s2)) < 1e-12, "Jacobi eigenvalues of the 1-D Laplacian (2+-sqrt2, 2)");
		double res = 0.;
		for(int k = 0; k < 3; k++) for(int i = 0; i < 3; i++) {
			double av = 0.;
			for(int j = 0; j < 3; j++) av += a(i, j) * vec(j, k);
			res = std::max(res, std::fabs(av - w[k] * vec(i, k)));
		}
		check(res < 1e-12, "Jacobi eigenvectors satisfy A v = w v");
		auto x = solve_linear(a, {1, 0, 1});
		check(std::fabs(x[0] - 1.) < 1e-12 && std::fabs(x[1] - 1.) < 1e-12 && std::fabs(x[2] - 1.) < 1e-12, "LU solve");
	}

	std::vector<double> pi_true;
	Matrix T = metastable_chain(pi_true);
	std::vector<double> w_true;
	{
		Matrix sym(5, 5);
		for(int i = 0; i < 5; i++) for(int j = 0; j < 5; j++) sym(i, j) = std::sqrt(pi_true[i]) * T(i, j) / std::sqrt(pi_true[j]);
		Matrix v;
		symmetric_eigen(sym, w_true, v);
	}
	// reversible MLE: exact on expected counts, close on sampled data
	{
		Matrix c(5, 5);
		for(int i = 0; i < 5; i++) for(int j = 0; j < 5; j++) c(i, j) = 1e6 * pi_true[i] * T(i, j);
		Matrix th;
		std::vector<double> ph;
		reversible_mle(c, th, ph);
		double e = 0.;
		for(size_t k = 0; k < th.data.size(); k++) e = std::max(e, std::fabs(th.data[k] - T.data[k]));
		check(e < 1e-8, "reversible MLE returns T exactly from expected counts");
	}
	auto data = sample_chain(T, 300, 300, rng);
	DTrajSet all = as_set(data);
	{
		MSM m = MSM::estimate(all, 1, 1., 5);
		double dpi = 0., dw = 0.;
		auto w = m.eigenvalues(5);
		for(int i = 0; i < 5; i++) {
			dpi = std::max(dpi, std::fabs(m.pi[i] - pi_true[i]));
			dw = std::max(dw, std::fabs(w[i] - w_true[i]));
		}
		check(dpi < 0.03, "stationary distribution recovered from a sampled chain (max error " + std::to_string(dpi) + ")");
		check(dw < 0.02, "eigenvalues recovered from a sampled chain (max error " + std::to_string(dw) + ")");
	}
	{
		ImpliedTimescales its = implied_timescales(all, {1, 2, 4, 8, 12}, 2, 30, 1., 1, 4);
		double its_true = -1. / std::log(w_true[1]);
		bool near = true;
		for(size_t a = 0; a < its.lags.size(); a++) near = near && std::fabs(its.its[a][0] - its_true) <= 3 * its.se[a][0] + 0.03 * its_true;
		check(near, "implied timescale flat and equal to the analytic value (" + std::to_string(its_true) + ")");
		check(its_flatness(its, 0, 1, 0.15, 2.), "its_flatness accepts the Markov chain");
	}
	{
		auto sets = metastable_sets(MSM::estimate(all, 2, 1., 5));
		int pass = 0;
		for(int s = 0; s < 4; s++) {
			std::mt19937_64 r2(100 + s);
			auto d = sample_chain(T, 200, 250, r2);
			CKResult ck = chapman_kolmogorov(as_set(d), 2, sets, 4, 60, 1., s, 3., 0.01, 4);
			pass += ck.passed ? 1 : 0;
		}
		check(pass == 4, "CK test passes for the Markov chain (4 of 4 seeds)");
		int failed = 0;
		for(int s = 0; s < 4; s++) {
			std::mt19937_64 r2(s);
			auto d = hidden_cycle(200, 250, r2);
			for(int lag : {1, 2}) {
				CKResult ck = chapman_kolmogorov(as_set(d), lag, {{0}, {1}}, 4, 60, 1., s, 3., 0.01, 4);
				failed += ck.passed ? 0 : 1;
			}
		}
		check(failed == 8, "NEGATIVE CONTROL: CK test FAILS for the non-Markovian chain at lag 1 and 2 (8 of 8)");
		std::mt19937_64 r3(1);
		auto d = hidden_cycle(400, 400, r3);
		CKResult ck = chapman_kolmogorov(as_set(d), 10, {{0}, {1}}, 3, 60, 1., 1, 3., 0.01, 4);
		check(ck.passed, "CK test passes for the same chain at lag 10");
		// slower hidden dynamics (stay probability 0.8): the observed timescale is finite and changes by 40 % between lag 1 and 4
		std::mt19937_64 r5(2);
		auto slow = hidden_cycle(300, 400, r5, 0.8);
		ImpliedTimescales its = implied_timescales(as_set(slow), {1, 2, 4}, 1, 20, 1., 1, 4);
		check(!its_flatness(its, 0, 1, 0.1, 2.) && std::isfinite(its.its[2][0]), "NEGATIVE CONTROL: timescale of the hidden-cycle chain is not flat at short lags");
	}
	{
		double p = 0.02, q = 0.05;
		Matrix t2(2, 2);
		t2(0, 0) = 1 - p; t2(0, 1) = p; t2(1, 0) = q; t2(1, 1) = 1 - q;
		std::vector<double> pi2 = {q / (p + q), p / (p + q)};
		TPTResult r = tpt_rates(t2, pi2, {0}, {1}, 2.);
		check(std::fabs(r.rate - p / 2.) < 1e-12 && std::fabs(r.mfpt_hit - 2. / p) < 1e-9, "TPT two-state rate and MFPT are analytic");
	}
	{
		Matrix t6(6, 6);
		for(int b = 0; b < 2; b++) {
			double blk[3][3] = {{0.9, 0.1, 0}, {0.1, 0.8, 0.1}, {0, 0.1, 0.9}};
			for(int i = 0; i < 3; i++) for(int j = 0; j < 3; j++) t6(3 * b + i, 3 * b + j) = blk[i][j];
		}
		std::mt19937_64 r4(0);
		std::vector<DTraj> d;
		for(int b = 0; b < 2; b++) {
			auto part = sample_chain(t6, 50, 200, r4, 3 * b);
			d.insert(d.end(), part.begin(), part.end());
		}
		StuckReport rep = stuck_report(as_set(d), 2, {{0, 1, 2}, {3, 4, 5}}, 1.);
		check(!rep.ok() && rep.has("disconnected") && rep.has("few_crossings"), "NEGATIVE CONTROL: disconnected basins are flagged as stuck");
		auto mixed = sample_chain(T, 200, 250, r4);
		StuckReport ok = stuck_report(as_set(mixed), 2, {}, 1.);
		check(ok.ok(), "well-mixed data are not flagged");
		// sets that do not cover the state space: transitions through the intermediate state 1 count, returns do not
		DTraj through, back;
		for(int r = 0; r < 12; r++) for(int s : {0, 1, 2, 1}) through.insert(through.end(), 5, s);
		for(int r = 0; r < 12; r++) for(int s : {0, 1}) back.insert(back.end(), 5, s);
		std::vector<DTraj> th{through}, bk{back, DTraj(120, 2)};
		StuckReport rt = stuck_report(as_set(th), 1, {{0}, {2}}, 1.);
		check(rt.set_transitions[0][1] == 12 && rt.set_transitions[1][0] == 11 && !rt.has("few_crossings"), "transitions through intermediate states are counted");
		StuckReport rb = stuck_report(as_set(bk), 1, {{0}, {2}}, 1.);
		check(rb.set_transitions[0][1] == 0 && rb.set_transitions[1][0] == 0 && rb.has("few_crossings"), "NEGATIVE CONTROL: returns from the intermediate are not transitions");
		std::vector<int> sa, sb;
		threshold_sets({4. - 4e-15, 4., 3.99, 1. + 4e-15, 1.01}, 4., 1., sa, sb);
		check(sa == std::vector<int>({0, 1}) && sb == std::vector<int>({3}), "clusters on the set threshold are included despite rounding");
		HysteresisTimes h;
		hysteresis_times({6, 6, 3, 0, 0, 3, 6, 6, 6}, 5., 1., 10., h);
		check(h.a_to_b.size() == 1 && h.a_to_b[0] == 30. && h.b_to_a.size() == 1 && h.b_to_a[0] == 30. && h.time_a == 60. && h.time_b == 30.,
				"hysteresis first-passage and residence times");
	}
	{
		FeatureSet fs;
		fs.dim = 2;
		fs.trajs.resize(1);
		std::normal_distribution<double> g(0., 0.3);
		double cx[3][2] = {{0, 0}, {5, 5}, {-5, 5}};
		for(int c = 0; c < 3; c++) for(int i = 0; i < 300; i++) {
			fs.trajs[0].push_back(cx[c][0] + g(rng));
			fs.trajs[0].push_back(cx[c][1] + g(rng));
		}
		KMeansDiscretizer km(3, 1, 4, {1., 1.});
		km.fit(fs);
		double err = 0.;
		for(int c = 0; c < 3; c++) {
			double best = 1e9;
			for(int k = 0; k < 3; k++) best = std::min(best, std::hypot(km.center(k)[0] - cx[c][0], km.center(k)[1] - cx[c][1]));
			err = std::max(err, best);
		}
		check(err < 0.1, "k-means recovers three blob centres (max error " + std::to_string(err) + ")");
	}
	std::cout << (failures ? "SELFTEST FAILED: " : "SELFTEST OK: ") << failures << " failure(s)\n";
	return failures ? 1 : 0;
}

}
