/**
 * @file    umbrex_selftest.cpp
 * @brief   Unit tests of the window-exchange rules (src/Utilities/UmbrellaExchange.*), no MPI and no simulation needed.
 *
 * They are the C++ counterpart of examples/OXPY_UMBREX/test_umbrex_core.py (the reference oracle): deterministic quantities are compared with the
 * numbers printed by the Python code, statistical ones with analytic answers. Every negative control uses the deliberately wrong sign-flipped rule
 * and must be detected. Toy: one scalar s with the free energy F(s) = 3 (s^2 - 1)^2 kT, 9 windows c = -2..2, k = 8 kT (spacing * sqrt(k) = 1.41).
 *
 * Run: ./umbrex_selftest   (exit code 0 = all passed; about 10 s)
 */

#include "Utilities/UmbrellaExchange.h"
#include "Utilities/oxDNAException.h"

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <functional>
#include <numeric>
#include <random>
#include <set>

using namespace umbrex;

static int n_fail = 0, n_check = 0;
#define CHECK(cond, ...) do { n_check++; if(!(cond)) { n_fail++; printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond); printf(__VA_ARGS__); printf("\n"); } } while(0)

static std::vector<double> linspace(double a, double b, int n) {
	std::vector<double> v(n);
	for(int i = 0; i < n; i++) v[i] = a + (b - a) * i / (n - 1);
	return v;
}

// --- deterministic agreement with the Python reference ------------------------------------------------------------------------------
static void test_reference_numbers() {
	Windows W({ 0., 1., 2.5 }, { 2., 3.5, 1.2 }, 0.7);
	CHECK(std::fabs(W.delta(0, 2, 0.3, -1.2) - (-2.772)) < 1e-12, "%.15g", W.delta(0, 2, 0.3, -1.2));
	CHECK(std::fabs(W.delta(1, 2, 2.0, 0.4) - (-2.5312)) < 1e-12, "");
	CHECK(std::fabs(W.delta(0, 1, -0.7, 1.9) - 4.732) < 1e-12, "");
	CHECK(std::fabs(accept_probability(0.37, Rule::METROPOLIS) - 0.6907343306373547) < 1e-14, "");
	CHECK(accept_probability(-0.4, Rule::METROPOLIS) == 1.0, "");
	CHECK(accept_probability(0.37, Rule::SIGNFLIP) == 1.0, "");
	CHECK(std::fabs(accept_probability(-0.4, Rule::SIGNFLIP) - 0.6703200460356393) < 1e-14, "");
	CHECK(window_pairs(9, 2) == (std::vector<std::pair<int, int>> { { 0, 1 }, { 2, 3 }, { 4, 5 }, { 6, 7 } }), "");
	CHECK(window_pairs(9, 3) == (std::vector<std::pair<int, int>> { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 } }), "");
}

static void test_joint_restraint() {
	Windows W( { 0., 1., 2.5 }, { 2., 3.5, 1.2 }, 0.7);
	// numbers of the Python reference (Windows.delta_joint)
	CHECK(std::fabs(W.delta(0, 2, std::vector<double> { 0.3, 1.1 }, std::vector<double> { -1.2, 2.0 }) - (-0.1008)) < 1e-10, "%.12g", W.delta(0, 2, std::vector<double> { 0.3, 1.1 }, std::vector<double> { -1.2, 2.0 }));
	CHECK(std::fabs(W.delta(0, 2, std::vector<double> { 0.3, 1.1 }, std::vector<double> { -1.2, 2.0 }) - (W.delta(0, 2, 0.3, -1.2) + W.delta(0, 2, 1.1, 2.0))) < 1e-12, "sum of the single-pair deltas");
	CHECK(std::fabs(W.delta(0, 1, std::vector<double> { 0.3 }, std::vector<double> { 1.9 }) - W.delta(0, 1, 0.3, 1.9)) < 1e-12, "m = 1");
	CHECK(std::fabs(W.delta(1, 2, std::vector<double> { 0.3, 0.9, 1.4 }, std::vector<double> { 2., 1.3, 0.2 }) - W.delta(2, 1, std::vector<double> { 2., 1.3, 0.2 }, std::vector<double> { 0.3, 0.9, 1.4 })) < 1e-12, "swap symmetry");
	Windows W9(linspace(-2, 2, 9), { 8. }, 1.0);
	std::mt19937_64 gen(9);
	std::normal_distribution<double> nd(0., 1.5);
	std::vector<double> cv(9);
	std::vector<std::vector<double>> cv2(9);
	for(int r = 0; r < 9; r++) {
		cv[r] = nd(gen);
		cv2[r] = { cv[r] };
	}
	std::vector<int> assign(9);
	std::iota(assign.begin(), assign.end(), 0);
	CHECK(exchange_step(W9, assign, cv, 4, 3, Rule::METROPOLIS, nullptr, true, nullptr) == exchange_step(W9, assign, cv2, 4, 3, Rule::METROPOLIS, nullptr, true, nullptr), "vector form equals scalar form for m = 1");
	std::string t = symmetric_mutual_traps_text( { { 5, 26 }, { 6, 25 } }, 0.155, 3.2, true, "umbrex", "u");
	size_t n_entries = 0, pos = 0;
	while((pos = t.find("type = mutual_trap", pos)) != std::string::npos) {
		n_entries++;
		pos++;
	}
	CHECK(n_entries == 4, "two entries per pair: %zu", n_entries);
	CHECK(t.find("particle = 26\n\tref_particle = 5") != std::string::npos && t.find("id = u1_b") != std::string::npos, "mirror entries and ids");
}

static void test_swap_symmetry_and_labels() {
	std::mt19937_64 gen(1);
	std::normal_distribution<double> nd(0., 1.5);
	Windows W({ 0., 1., 2.5 }, { 2., 3.5, 1.2 }, 0.7);
	for(int t = 0; t < 200; t++) {
		int wa = t % 3, wb = (t + 1 + t / 3 % 2) % 3;
		if(wa == wb) continue;
		double sa = nd(gen), sb = nd(gen);
		double d1 = W.delta(wa, wb, sa, sb), d2 = W.delta(wb, wa, sb, sa);
		CHECK(std::fabs(d1 - d2) < 1e-12, "swap seen from the other replica");
		CHECK(std::fabs(accept_probability(d1, Rule::METROPOLIS) / accept_probability(-d1, Rule::METROPOLIS) / std::exp(-d1) - 1.) < 1e-9, "acc(x->y)/acc(y->x)");
	}
	// relabelling the replicas does not change the decisions
	Windows W9(linspace(-2, 2, 9), { 8. }, 1.0);
	std::vector<double> cv(9);
	for(auto &c : cv) c = nd(gen);
	std::vector<int> assign(9);
	std::iota(assign.begin(), assign.end(), 0);
	auto a1 = exchange_step(W9, assign, cv, 4, 7, Rule::METROPOLIS, nullptr, true, nullptr);
	std::vector<int> perm = { 3, 7, 1, 8, 0, 5, 2, 6, 4 }; // replica r becomes perm[r]
	std::vector<double> cv2(9);
	std::vector<int> assign2(9);
	for(int r = 0; r < 9; r++) {
		cv2[perm[r]] = cv[r];
		assign2[perm[r]] = assign[r];
	}
	auto a2 = exchange_step(W9, assign2, cv2, 4, 7, Rule::METROPOLIS, nullptr, true, nullptr);
	bool same = true;
	for(int r = 0; r < 9; r++) same = same && a2[perm[r]] == a1[r];
	CHECK(same, "label invariance");
	// invalid assignments are refused
	bool threw = false;
	try {
		exchange_step(W9, { 0, 0, 1, 2, 3, 4, 5, 6, 7 }, cv, 1, 1, Rule::METROPOLIS, nullptr, true, nullptr);
	}
	catch(oxDNAException &) {
		threw = true;
	}
	CHECK(threw, "non-permutation");
	// the stream of a block is reproducible and differs between blocks and seeds
	CHECK(block_uniforms(5, 10, 4) == block_uniforms(5, 10, 4), "");
	CHECK(block_uniforms(5, 10, 4) != block_uniforms(5, 11, 4) && block_uniforms(5, 10, 4) != block_uniforms(6, 10, 4), "");
	auto u = block_uniforms(3, 1, 200000);
	double mean = 0., var = 0.;
	for(double x : u) mean += x;
	mean /= u.size();
	for(double x : u) var += (x - mean) * (x - mean);
	var /= u.size();
	CHECK(std::fabs(mean - 0.5) < 0.004 && std::fabs(var - 1. / 12) < 0.002, "uniform stream %g %g", mean, var);
}

// --- detailed balance of the swap kernel, counted on exact joint-state draws --------------------------------------------------------
static double detailed_balance_max_z(Rule rule) {
	Windows W({ 0., 1. }, { 2., 3. }, 1.0);
	const double svals[3] = { 0., 1., 2. };
	struct State {
		double s0, s1;
		int perm;
	};
	std::vector<State> states;
	std::vector<double> p;
	for(int perm = 0; perm < 2; perm++) {
		for(double s0 : svals) {
			for(double s1 : svals) {
				int w0 = perm == 0 ? 0 : 1, w1 = 1 - w0;
				states.push_back( { s0, s1, perm });
				p.push_back(std::exp(-(W.energy(w0, s0) + W.energy(w1, s1))));
			}
		}
	}
	std::mt19937_64 gen(5);
	std::discrete_distribution<int> pick(p.begin(), p.end());
	int n = (int) states.size();
	std::vector<std::vector<double>> N(n, std::vector<double>(n, 0.));
	for(int t = 0; t < 200000; t++) {
		int i = pick(gen);
		const State &st = states[i];
		std::vector<int> assign = st.perm == 0 ? std::vector<int> { 0, 1 } : std::vector<int> { 1, 0 };
		auto out = exchange_step(W, assign, { st.s0, st.s1 }, 2, (uint64_t) t, rule, nullptr, true, nullptr);
		int perm_new = out[0] == 0 ? 0 : 1;
		int j = i;
		for(int k = 0; k < n; k++) {
			if(states[k].s0 == st.s0 && states[k].s1 == st.s1 && states[k].perm == perm_new) j = k;
		}
		N[i][j] += 1;
	}
	double zmax = 0.;
	int npairs = 0;
	for(int i = 0; i < n; i++) {
		for(int j = i + 1; j < n; j++) {
			double tot = N[i][j] + N[j][i];
			if(tot >= 25) {
				zmax = std::max(zmax, std::fabs(N[i][j] - N[j][i]) / std::sqrt(tot));
				npairs++;
			}
		}
	}
	CHECK(npairs >= 8, "pairs with enough counts: %d", npairs);
	return zmax;
}

static void test_detailed_balance() {
	double z_ok = detailed_balance_max_z(Rule::METROPOLIS), z_bad = detailed_balance_max_z(Rule::SIGNFLIP);
	printf("  detailed balance: max |z| metropolis %.2f (< 4), signflip %.2f (> 8)\n", z_ok, z_bad);
	CHECK(z_ok < 4.0, "%g", z_ok);
	CHECK(z_bad > 8.0, "negative control not detected: %g", z_bad);
}

// --- toy sampler with an analytic answer --------------------------------------------------------------------------------------------
static double toy_F(double s) {
	return 3. * (s * s - 1.) * (s * s - 1.);
}

struct ToyResult {
	std::vector<std::vector<double>> by_window;
	ExchangeStats stats;
	std::vector<int> assign;
};

/// R replicas, Metropolis dynamics of s in F(s) + U_w(s), exchange stage as in the MPI program. The stream of replica r at block b is stateless.
static ToyResult run_toy(const Windows &W, int n_blocks, int steps, uint64_t seed, Rule rule, bool exchange, int equil, int start_block = 0,
		const std::vector<double> *s_init = nullptr, const std::vector<int> *assign_init = nullptr, ExchangeStats *stats_init = nullptr) {
	int R = W.size();
	std::vector<double> s(R);
	std::vector<int> assign(R);
	for(int r = 0; r < R; r++) {
		s[r] = s_init ? (*s_init)[r] : W.centers[r];
		assign[r] = assign_init ? (*assign_init)[r] : r;
	}
	ToyResult res;
	res.by_window.assign(R, {});
	res.stats = stats_init ? *stats_init : ExchangeStats(R, R);
	for(int b = start_block + 1; b <= n_blocks; b++) {
		for(int r = 0; r < R; r++) {
			auto u = block_uniforms(seed * 1000003ULL + 17 + r, b, 2 * steps);
			double x = s[r];
			int w = assign[r];
			double e0 = toy_F(x) + W.energy(w, x);
			for(int i = 0; i < steps; i++) {
				double x1 = x + 0.3 * (2 * u[2 * i] - 1) * 1.7320508; // uniform step with s.d. 0.3
				double e1 = toy_F(x1) + W.energy(w, x1);
				double d = W.beta * (e1 - e0);
				if(d <= 0 || u[2 * i + 1] < std::exp(-d)) {
					x = x1;
					e0 = e1;
				}
			}
			s[r] = x;
		}
		for(int r = 0; r < R; r++) res.by_window[assign[r]].push_back(s[r]);
		bool active = exchange && b > equil;
		assign = exchange_step(W, assign, s, b, seed, exchange ? rule : Rule::NEVER, &res.stats, active, nullptr);
	}
	res.assign = assign;
	return res;
}

/// Sokal automatic-window integrated autocorrelation time (0.5 for white noise)
static double tau_int(const std::vector<double> &x) {
	int n = (int) x.size();
	double mean = std::accumulate(x.begin(), x.end(), 0.) / n, var = 0.;
	for(double v : x) var += (v - mean) * (v - mean);
	var /= n;
	if(var <= 0) return n;
	double tau = 0.5;
	for(int t = 1; t < std::min(n / 2, 2000); t++) {
		double c = 0.;
		for(int i = 0; i + t < n; i++) c += (x[i] - mean) * (x[i + t] - mean);
		tau += c / (n - t) / var;
		if(t >= 5 * tau) break;
	}
	return std::max(tau, 0.5);
}

/// per-window analytic mean and variance of F + U_w
static void analytic(const Windows &W, int w, double &mean, double &var) {
	double z = 0., m = 0., m2 = 0.;
	for(double s = -6; s <= 6; s += 0.0005) {
		double p = std::exp(-W.beta * (toy_F(s) + W.energy(w, s)));
		z += p;
		m += p * s;
		m2 += p * s * s;
	}
	mean = m / z;
	var = m2 / z - mean * mean;
}

static double window_chi2(const Windows &W, const ToyResult &res, double &zmax, int skip = 100) {
	double chi2 = 0.;
	zmax = 0.;
	for(int w = 0; w < W.size(); w++) {
		std::vector<double> x(res.by_window[w].begin() + skip, res.by_window[w].end());
		double mean = std::accumulate(x.begin(), x.end(), 0.) / x.size(), am, av;
		analytic(W, w, am, av);
		double neff = x.size() / (2 * tau_int(x));
		double z = (mean - am) / std::sqrt(av / neff);
		chi2 += z * z;
		zmax = std::max(zmax, std::fabs(z));
	}
	return chi2;
}

static void test_toy() {
	Windows W(linspace(-2, 2, 9), { 8. }, 1.0);
	ToyResult ok = run_toy(W, 3000, 20, 3, Rule::METROPOLIS, true, 100);
	ToyResult flip = run_toy(W, 3000, 20, 3, Rule::SIGNFLIP, true, 100);
	ToyResult indep = run_toy(W, 3000, 20, 3, Rule::METROPOLIS, false, 100);
	double zmax_ok, zmax_flip, zmax_ind;
	double chi_ok = window_chi2(W, ok, zmax_ok), chi_flip = window_chi2(W, flip, zmax_flip), chi_ind = window_chi2(W, indep, zmax_ind);
	printf("  toy: window-mean chi2 (9 windows) exchange %.1f, independent %.1f, signflip %.1f (max|z| %.1f)\n", chi_ok, chi_ind, chi_flip, zmax_flip);
	CHECK(chi_ok < 35., "%g", chi_ok);
	CHECK(chi_ind < 35., "%g", chi_ind);
	CHECK(chi_flip > 100. && zmax_flip > 6., "negative control not detected: chi2 %g max|z| %g", chi_flip, zmax_flip);

	double med = 0., minacc = 1., ident_min_ok = 10., ident_max_ok = 0., ident_min_flip = 10.;
	std::vector<double> acc;
	for(int p = 0; p < 8; p++) {
		acc.push_back(ok.stats.acceptance(p));
		minacc = std::min(minacc, ok.stats.acceptance(p));
		ident_min_ok = std::min(ident_min_ok, ok.stats.swap_identity(p));
		ident_max_ok = std::max(ident_max_ok, ok.stats.swap_identity(p));
		ident_min_flip = std::min(ident_min_flip, flip.stats.swap_identity(p));
	}
	for(int p = 0; p < 8; p++) printf("  pair %d: acc ok %.2f flip %.2f identity ok %.2f flip %.2f\n", p, ok.stats.acceptance(p), flip.stats.acceptance(p), ok.stats.swap_identity(p), flip.stats.swap_identity(p));
	std::sort(acc.begin(), acc.end());
	med = 0.5 * (acc[3] + acc[4]);
	printf("  toy: swap acceptance median %.2f min %.2f, identity in [%.2f, %.2f], signflip identity min %.2f, round trips min %lld\n", med, minacc, ident_min_ok, ident_max_ok, ident_min_flip, *std::min_element(ok.stats.end_to_end.begin(), ok.stats.end_to_end.end()) / 2);
	CHECK(med > 0.2 && minacc > 0.05, "");
	// the swap identity is printed for information only: it is a noisy estimator (2 of 6 correct runs of the Python prototype had a pair below 0.7)
	(void) ident_min_ok; (void) ident_max_ok; (void) ident_min_flip;
	long long rt_min = 1000000;
	for(long long e : ok.stats.end_to_end) rt_min = std::min(rt_min, e / 2);
	CHECK(rt_min >= 2, "round trips %lld", rt_min);
	// the wrong rule swaps MORE: it cannot be seen from the acceptance alone
	double mean_ok = 0., mean_flip = 0.;
	for(int p = 0; p < 8; p++) {
		mean_ok += ok.stats.acceptance(p) / 8;
		mean_flip += flip.stats.acceptance(p) / 8;
	}
	CHECK(mean_flip > mean_ok, "");
	// each block has one replica per window
	size_t n0 = ok.by_window[0].size();
	for(int w = 0; w < 9; w++) CHECK(ok.by_window[w].size() == n0, "window %d has %zu samples", w, ok.by_window[w].size());
}

static void test_restart_equivalence() {
	Windows W(linspace(-2, 2, 9), { 8. }, 1.0);
	// the statistics survive a text round trip (they are what a checkpoint stores)
	ToyResult full = run_toy(W, 60, 10, 11, Rule::METROPOLIS, true, 5);
	CHECK(ExchangeStats::from_text(full.stats.to_text()).to_text() == full.stats.to_text(), "stats text round trip");
	// bit-exact resume of the exchange stage alone: same cvs fed in from a recorded history give the same assignments
	std::mt19937_64 gen(2);
	std::normal_distribution<double> nd(0., 1.2);
	std::vector<std::vector<double>> hist(60, std::vector<double>(9));
	for(auto &h : hist) for(auto &x : h) x = nd(gen);
	std::vector<int> a(9);
	std::iota(a.begin(), a.end(), 0);
	ExchangeStats st_full(9, 9);
	std::vector<int> a_full = a;
	for(int b = 1; b <= 60; b++) a_full = exchange_step(W, a_full, hist[b - 1], b, 9, Rule::METROPOLIS, &st_full, true, nullptr);
	ExchangeStats st_a(9, 9);
	std::vector<int> a_split = a;
	for(int b = 1; b <= 30; b++) a_split = exchange_step(W, a_split, hist[b - 1], b, 9, Rule::METROPOLIS, &st_a, true, nullptr);
	ExchangeStats st_b = ExchangeStats::from_text(st_a.to_text());
	for(int b = 31; b <= 60; b++) a_split = exchange_step(W, a_split, hist[b - 1], b, 9, Rule::METROPOLIS, &st_b, true, nullptr);
	CHECK(a_split == a_full && st_b.to_text() == st_full.to_text(), "resumed exchange stage differs");
}

static void test_symmetric_trap_text() {
	std::string t = symmetric_mutual_trap_text(3, 17, 10., 5., true, "umbrex", "umb");
	size_t first = t.find("type = mutual_trap");
	CHECK(first != std::string::npos && t.find("type = mutual_trap", first + 1) != std::string::npos, "two entries");
	CHECK(t.find("particle = 3\n\tref_particle = 17") != std::string::npos && t.find("particle = 17\n\tref_particle = 3") != std::string::npos, "mirror entries");
	CHECK(t.find("stiff = 10") != std::string::npos && t.find("r0 = 5") != std::string::npos && t.find("PBC = 1") != std::string::npos, "");
	bool threw = false;
	try {
		symmetric_mutual_trap_text(3, 3, 1., 1., true, "g", "i");
	}
	catch(oxDNAException &) {
		threw = true;
	}
	CHECK(threw, "same particle refused");
	CHECK(rule_from_string("signflip") == Rule::SIGNFLIP, "");
	threw = false;
	try {
		rule_from_string("nonsense");
	}
	catch(oxDNAException &) {
		threw = true;
	}
	CHECK(threw, "unknown rule refused");
	threw = false;
	try {
		Windows({ 0., 1. }, { 1., 2., 3. }, 1.);
	}
	catch(oxDNAException &) {
		threw = true;
	}
	CHECK(threw, "bad stiffness count refused");
}

int main() {
	test_reference_numbers();
	test_swap_symmetry_and_labels();
	test_symmetric_trap_text();
	test_joint_restraint();
	test_restart_equivalence();
	test_detailed_balance();
	test_toy();
	printf("%d checks, %d failed\n", n_check, n_fail);
	return n_fail == 0 ? 0 : 1;
}
