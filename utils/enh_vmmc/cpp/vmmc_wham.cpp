/*
 * vmmc_wham.cpp : equilibrium analysis of native VMMC umbrella runs (two-state quantities, gates E1-E6).
 *
 * Algorithm (identical to the Python reference utils/enh_vmmc/{vmmc_tools,vmmc_analysis,analyze_two_state}.py):
 *   1. Each run is a time series of the integer order-parameter state s_t and of the weight w(s_t) that the run
 *      printed (energy.dat of VMMC_CPUBackend, last two columns).  The run samples p_b(s) ~ p(s) w(s).
 *   2. Burn-in: Chodera (2016) equilibration detection on the state series (maximise (T-t0)/(2 tau_int)).
 *   3. WHAM on the discrete states: p(s) = sum_r n_r(s) / sum_r N_r w_r(s)/Z_r, Z_r = sum_s w_r(s) p(s).
 *      MBAR is solved on the same samples (thinned by 2 tau_int) as an algebraically independent cross-check.
 *   4. Uncertainties: circular block bootstrap (block >= 2 tau_int) of every run.
 *   5. Reported: ratio r(nb) = P(n >= nb)/P(n < nb), K = r / c_box (association) or r (folding), dG = -kT ln K,
 *      and the gates E1 (two-sided), E2 (halves), E3 (ESS), E4 (CI, plateau), E5 (halves/seeds/MBAR), E6 (thresholds).
 *
 * Input file (oxDNA style "key = value", repeated key "run"):
 *   T_celsius = 72            c_box = 3.3585e-4 (optional; absent -> folding, dimensionless K)
 *   thresholds = 1, 2, 3      primary = 1           nboot = 200        rng_seed = 1        output = result.txt
 *   run = <name> <side> <seed> <weights_file> <energy.dat> [<energy.dat> ...]     (files in chunk order)
 * Several order parameters: nop = k (the k columns before the weight), threshold_op = index of the component that
 * defines bound/folded and the series used for burn-in and tau_int; weights files have k integers + the weight.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using std::string;
using std::vector;

static const double R_KCAL = 1.98720425864083e-3;

// Several order parameters: the state of a run is a tuple (s_0 .. s_{nop-1}) (the nop columns before the weight in
// energy.dat); it is mapped to the integer id  sum_i s_i * stride_i  with strides from the largest value seen in the
// weights files.  `threshold_op` selects the component that defines bound/folded (n >= threshold) and the series used
// for burn-in and tau_int.
static int g_nop = 1, g_threshold_op = 0;
static vector<int> g_stride, g_size, g_compval;   // g_compval[id] = value of the threshold component of state id

struct Run {
	string name, side;
	int seed = 0;
	vector<int> state;          // full series of the combined state id
	vector<vector<int>> raw;    // tuples as read
	vector<int> comp;           // full series of the order-parameter component used for burn-in/tau/thresholds
	vector<double> weight_series;
	std::map<vector<int>, double> wmap;   // weights file content
	vector<double> wvec;        // weight per combined state id
	int t0 = 0;                 // burn-in length (samples)
	double tau = 0.5;           // integrated autocorrelation time of the post burn-in series (samples)
	vector<int> ids() const { return vector<int>(state.begin() + t0, state.end()); }
};

[[noreturn]] static void die(const string &msg) {
	std::cerr << "vmmc_wham: " << msg << std::endl;
	std::exit(1);
}

static string trim(const string &s) {
	size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
	return a == string::npos ? "" : s.substr(a, b - a + 1);
}

static vector<string> split_ws(const string &s) {
	std::istringstream is(s);
	vector<string> out;
	string t;
	while(is >> t) out.push_back(t);
	return out;
}

/* ---------------------------------------------------------------- readers */
static void read_energy(const string &path, bool skip_first, Run &r) {
	std::ifstream f(path);
	if(!f) die("cannot open " + path);
	string line;
	bool first = true;
	while(std::getline(f, line)) {
		vector<string> t = split_ws(line);
		if(t.empty()) continue;
		if(t.size() < 4) die(path + ": line with fewer than 4 columns");
		if(first && skip_first) { first = false; continue; }   // a chunk repeats the last state of the previous one
		first = false;
		if((int) t.size() < g_nop + 2) die(path + ": fewer columns than nop + 2");
		vector<int> tup(g_nop);
		for(int i = 0; i < g_nop; i++) tup[i] = (int) std::lround(std::stod(t[t.size() - 1 - g_nop + i]));
		r.raw.push_back(tup);
		r.weight_series.push_back(std::stod(t[t.size() - 1]));
	}
}

static std::map<vector<int>, double> read_weights(const string &path) {
	std::ifstream f(path);
	if(!f) die("cannot open weights file " + path);
	std::map<vector<int>, double> w;
	string line;
	int ln = 0;
	while(std::getline(f, line)) {
		++ln;
		line = trim(line);
		if(line.empty() || line[0] == '#') continue;
		vector<string> t = split_ws(line);
		if((int) t.size() != g_nop + 1) die(path + " line " + std::to_string(ln) + ": expected nop integers and a weight");
		vector<int> tup(g_nop);
		for(int i = 0; i < g_nop; i++) tup[i] = std::stoi(t[i]);
		w[tup] = std::stod(t[g_nop]);
	}
	return w;
}

/* ---------------------------------------------------------------- statistics */
// Sokal automatic windowing of the integrated autocorrelation time (units of samples), direct sums.
static double tau_int(const double *x, int n, double c = 5.0) {
	if(n < 8) return n;
	double mean = 0;
	for(int i = 0; i < n; i++) mean += x[i];
	mean /= n;
	vector<double> d(n);
	double c0 = 0;
	for(int i = 0; i < n; i++) { d[i] = x[i] - mean; c0 += d[i] * d[i]; }
	if(c0 == 0) return 0.5;
	double tau = 0.5;
	int maxlag = n / 2;
	for(int k = 1; k < maxlag; k++) {
		double ck = 0;
		for(int i = 0; i + k < n; i++) ck += d[i] * d[i + k];
		tau += ck / c0;      // same normalisation as the FFT version of the reference (acf[k] = ck/c0)
		if(k >= c * tau) break;
	}
	return std::max(tau, 0.5);
}

static vector<double> to_double(const vector<int> &v, int from = 0) {
	return vector<double>(v.begin() + from, v.end());
}

// Chodera (JCTC 12, 1799 (2016)): the t0 maximising (T - t0)/g(t0), g = 2 tau_int
static int detect_equilibration(const vector<double> &x, int nmin = 50, int ncand = 60) {
	int T = (int) x.size();
	if(T < 2 * nmin) return 0;
	int best_t0 = 0;
	double best = -1;
	int last = -1;
	for(int k = 0; k < ncand; k++) {
		int t0 = (int) ((double) (T - nmin) * k / (ncand - 1));
		if(t0 == last) continue;
		last = t0;
		double g = 2.0 * tau_int(x.data() + t0, T - t0);
		double neff = (T - t0) / std::max(g, 1.0);
		if(neff > best) { best = neff; best_t0 = t0; }
	}
	return best_t0;
}

/* ---------------------------------------------------------------- WHAM and MBAR on a discrete state space */
// counts[r][s], wmat[r][s] -> p[s] (sum 1); Z[r]
static void wham(const vector<vector<double>> &counts, const vector<vector<double>> &wmat, vector<double> &p, vector<double> &Z) {
	size_t R = counts.size(), S = counts[0].size();
	vector<double> N(R, 0), num(S, 0);
	for(size_t r = 0; r < R; r++)
		for(size_t s = 0; s < S; s++) { N[r] += counts[r][s]; num[s] += counts[r][s]; }
	Z.assign(R, 1.0);
	p.assign(S, 1.0 / S);
	for(int it = 0; it < 20000; it++) {
		vector<double> pn(S, 0);
		double tot = 0;
		for(size_t s = 0; s < S; s++) {
			double den = 0;
			for(size_t r = 0; r < R; r++) den += N[r] * wmat[r][s] / Z[r];
			pn[s] = den > 0 ? num[s] / den : 0;
			tot += pn[s];
		}
		for(size_t s = 0; s < S; s++) pn[s] /= tot;
		double dz = 0, dp = 0;
		for(size_t r = 0; r < R; r++) {
			double zn = 0;
			for(size_t s = 0; s < S; s++) zn += wmat[r][s] * pn[s];
			dz = std::max(dz, std::fabs(std::log(zn / Z[r])));
			Z[r] = zn;
		}
		for(size_t s = 0; s < S; s++) dp = std::max(dp, std::fabs(pn[s] - p[s]));
		p = pn;
		if(dz < 1e-12 && dp < 1e-15) break;
	}
}

// MBAR on individual samples; log-sum-exp throughout.  sample_state[n], sample_run[n].
static vector<double> mbar(const vector<int> &sample_state, const vector<int> &sample_run, const vector<vector<double>> &wmat) {
	size_t R = wmat.size(), S = wmat[0].size(), n = sample_state.size();
	vector<double> N(R, 0);
	for(int r : sample_run) N[r] += 1;
	vector<vector<double>> lw(R, vector<double>(S));
	for(size_t r = 0; r < R; r++)
		for(size_t s = 0; s < S; s++) lw[r][s] = wmat[r][s] > 0 ? std::log(wmat[r][s]) : -INFINITY;
	vector<double> f(R, 0.0), wn(n);
	for(int it = 0; it < 5000; it++) {
		for(size_t k = 0; k < n; k++) {
			double m = -INFINITY;
			for(size_t r = 0; r < R; r++) m = std::max(m, lw[r][sample_state[k]] + std::log(N[r]) + f[r]);
			double sum = 0;
			for(size_t r = 0; r < R; r++) sum += std::exp(lw[r][sample_state[k]] + std::log(N[r]) + f[r] - m);
			wn[k] = -(m + std::log(sum));
		}
		double d = 0;
		for(size_t r = 0; r < R; r++) {
			double m = -INFINITY;
			for(size_t k = 0; k < n; k++) m = std::max(m, lw[r][sample_state[k]] + wn[k]);
			double sum = 0;
			for(size_t k = 0; k < n; k++) sum += std::exp(lw[r][sample_state[k]] + wn[k] - m);
			double fn = -(m + std::log(sum));
			d = std::max(d, std::fabs(fn - f[r]));
			f[r] = fn;
		}
		if(d < 1e-10) break;
	}
	vector<double> p(S, 0.0);
	double mx = *std::max_element(wn.begin(), wn.end()), tot = 0;
	for(size_t k = 0; k < n; k++) p[sample_state[k]] += std::exp(wn[k] - mx);
	for(double v : p) tot += v;
	for(double &v : p) v /= tot;
	return p;
}

/* ---------------------------------------------------------------- run-set helpers */
struct Set {
	int S = 0;
	vector<const Run *> runs;
	vector<vector<int>> ids;                 // series used for the estimate (may be a slice or a resample)
	vector<vector<double>> wmat() const {
		vector<vector<double>> w;
		for(auto r : runs) w.push_back(r->wvec);
		return w;
	}
	vector<double> p() const {
		vector<vector<double>> c(runs.size(), vector<double>(S, 0.0));
		for(size_t i = 0; i < runs.size(); i++)
			for(int s : ids[i]) c[i][s] += 1;
		vector<double> pp, Z;
		wham(c, wmat(), pp, Z);
		return pp;
	}
};

static vector<int> block_resample(const vector<int> &x, int L, std::mt19937_64 &rng) {
	int n = (int) x.size();
	int nb = (n + L - 1) / L;
	std::uniform_int_distribution<int> U(0, n - 1);
	vector<int> out;
	out.reserve(n);
	for(int b = 0; b < nb; b++) {
		int s = U(rng);
		for(int k = 0; k < L && (int) out.size() < n; k++) out.push_back(x[(s + k) % n]);
	}
	return out;
}

static double ratio(const vector<double> &p, int nb) {
	double pb = 0, pu = 0;
	for(size_t s = 0; s < p.size(); s++) (g_compval[s] >= nb ? pb : pu) += p[s];
	return pb / pu;
}

static double stddev(const vector<double> &v) {
	double m = std::accumulate(v.begin(), v.end(), 0.0) / v.size(), s = 0;
	for(double x : v) s += (x - m) * (x - m);
	return std::sqrt(s / v.size());
}

static double mean_state(const vector<double> &p) {      // mean of the threshold component
	double m = 0, t = 0;
	for(size_t s = 0; s < p.size(); s++) { m += g_compval[s] * p[s]; t += p[s]; }
	return m / t;
}

static vector<double> marginal(const vector<double> &p) {   // distribution of the threshold component
	vector<double> m(g_size[g_threshold_op], 0.0);
	for(size_t s = 0; s < p.size(); s++) m[g_compval[s]] += p[s];
	return m;
}

static double ks(const vector<double> &a, const vector<double> &b) {
	double ca = 0, cb = 0, sa = 0, sb = 0, d = 0;
	for(double v : a) sa += v;
	for(double v : b) sb += v;
	for(size_t s = 0; s < a.size(); s++) { ca += a[s] / sa; cb += b[s] / sb; d = std::max(d, std::fabs(ca - cb)); }
	return d;
}

int main(int argc, char **argv) {
	if(argc != 2) die("usage: vmmc_wham input_file");
	std::ifstream in(argv[1]);
	if(!in) die(string("cannot open ") + argv[1]);
	double T_c = 25, c_box = 0;
	vector<int> thresholds{1};
	int primary = 1, nboot = 200;
	unsigned long rng_seed = 1;
	string output = "-";
	vector<Run> runs;
	string line;
	while(std::getline(in, line)) {
		size_t h = line.find('#');
		if(h != string::npos) line = line.substr(0, h);
		line = trim(line);
		if(line.empty()) continue;
		size_t eq = line.find('=');
		if(eq == string::npos) die("line without '=': " + line);
		string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
		if(k == "T_celsius") T_c = std::stod(v);
		else if(k == "c_box") c_box = std::stod(v);
		else if(k == "primary") primary = std::stoi(v);
		else if(k == "nboot") nboot = std::stoi(v);
		else if(k == "rng_seed") rng_seed = std::stoul(v);
		else if(k == "nop") g_nop = std::stoi(v);
		else if(k == "threshold_op") g_threshold_op = std::stoi(v);
		else if(k == "output") output = v;
		else if(k == "thresholds") {
			thresholds.clear();
			for(char &c : v) if(c == ',') c = ' ';
			for(auto &t : split_ws(v)) thresholds.push_back(std::stoi(t));
		}
		else if(k == "run") {
			vector<string> t = split_ws(v);
			if(t.size() < 5) die("run needs: name side seed weights_file energy_file...");
			Run r;
			r.name = t[0]; r.side = t[1]; r.seed = std::stoi(t[2]);
			r.wmap = read_weights(t[3]);
			for(size_t i = 4; i < t.size(); i++) read_energy(t[i], i > 4, r);
			runs.push_back(r);
		}
		else die("unknown key " + k);
	}
	if(runs.empty()) die("no runs");
	// state space: sizes per order parameter from all weights files and all series, strides with component 0 fastest
	g_size.assign(g_nop, 1);
	for(auto &r : runs) {
		for(auto &kv : r.wmap) for(int i = 0; i < g_nop; i++) g_size[i] = std::max(g_size[i], kv.first[i] + 1);
		for(auto &tup : r.raw) for(int i = 0; i < g_nop; i++) g_size[i] = std::max(g_size[i], tup[i] + 1);
	}
	if(g_threshold_op < 0 || g_threshold_op >= g_nop) die("threshold_op out of range");
	g_stride.assign(g_nop, 1);
	for(int i = 1; i < g_nop; i++) g_stride[i] = g_stride[i - 1] * g_size[i - 1];
	int S = g_stride[g_nop - 1] * g_size[g_nop - 1];
	g_compval.resize(S);
	for(int id = 0; id < S; id++) g_compval[id] = (id / g_stride[g_threshold_op]) % g_size[g_threshold_op];
	auto id_of = [&](const vector<int> &tup) { int id = 0; for(int i = 0; i < g_nop; i++) id += tup[i] * g_stride[i]; return id; };
	for(auto &r : runs) {
		r.wvec.assign(S, 0.0);
		for(auto &kv : r.wmap) r.wvec[id_of(kv.first)] = kv.second;
		for(auto &tup : r.raw) { r.state.push_back(id_of(tup)); r.comp.push_back(tup[g_threshold_op]); }
		r.t0 = detect_equilibration(to_double(r.comp));
		r.tau = tau_int(to_double(r.comp, r.t0).data(), (int) r.comp.size() - r.t0);
		for(size_t i = r.t0; i < r.state.size(); i++)
			if(r.weight_series[i] <= 0) die("run " + r.name + ": sample with weight 0 after burn-in (start outside the window?)");
	}
	double kT = R_KCAL * (T_c + 273.15);
	std::ostringstream out;
	out.precision(8);
	out << "T_celsius " << T_c << "\nkT_kcal " << kT << "\nnruns " << runs.size() << "\nnstates " << S << "\n";
	Set all;
	all.S = S;
	vector<int> block;
	for(auto &r : runs) {
		all.runs.push_back(&r);
		all.ids.push_back(r.ids());
		block.push_back(std::max((int) std::ceil(2 * r.tau), 1));
		out << "run " << r.name << " side " << r.side << " seed " << r.seed << " n " << r.state.size() << " t0 " << r.t0 << " tau " << r.tau
			<< " len_over_tau " << (double) (r.state.size() - r.t0) / r.tau << "\n";
	}
	vector<double> p = all.p();
	out << "p";
	for(double v : p) out << " " << v;
	out << "\nF_kT";
	double pmax = *std::max_element(p.begin(), p.end());
	for(double v : p) out << " " << -std::log(v / pmax);
	out << "\n";

	// a side of the two-state split that was never sampled gives no equilibrium constant: say so instead of failing
	for(int nb : thresholds) {
		double r0 = ratio(p, nb);
		if(!(r0 > 0) || !std::isfinite(r0)) {
			out << "RESULT none: no sample on one side of the split n >= " << nb << " (P(bound) or P(unbound) is 0); E9 not evaluable\n";
			if(output == "-") std::cout << out.str(); else { std::ofstream o(output); o << out.str(); }
			return 0;
		}
	}
	std::mt19937_64 rng(rng_seed);
	auto boot = [&](const Set &set, const vector<int> &blk, int nb, auto fun) {
		vector<vector<double>> res;
		for(int b = 0; b < nb; b++) {
			Set rs = set;
			for(size_t i = 0; i < rs.ids.size(); i++) rs.ids[i] = block_resample(set.ids[i], blk[i], rng);
			res.push_back(fun(rs.p()));
		}
		return res;
	};
	auto percentile = [](vector<double> v, double q) {
		if(v.empty()) return (double) NAN;
		std::sort(v.begin(), v.end());
		double pos = q * (v.size() - 1);
		size_t lo = (size_t) std::floor(pos), hi = (size_t) std::ceil(pos);
		return v[lo] + (v[hi] - v[lo]) * (pos - lo);
	};

	// thresholds
	auto lnr_fun = [&](const vector<double> &pp) {
		vector<double> v;
		for(int nb : thresholds) v.push_back(std::log(ratio(pp, nb)));
		return v;
	};
	vector<double> lnr = lnr_fun(p);
	auto boots = boot(all, block, nboot, lnr_fun);
	vector<double> spread;
	double ci_primary = 0;
	for(size_t i = 0; i < thresholds.size(); i++) {
		vector<double> b;
		for(auto &x : boots) if(std::isfinite(x[i])) b.push_back(x[i]);
		double lo = percentile(b, 0.025), hi = percentile(b, 0.975);
		double lnK = lnr[i] - (c_box > 0 ? std::log(c_box) : 0.0);
		out << "threshold " << thresholds[i] << " ln_ratio " << lnr[i] << " ci95 " << lo << " " << hi << " width_kT " << (hi - lo)
			<< " ln_K " << lnK << " dG_kcal " << -kT * lnK << "\n";
		if(thresholds[i] == primary) ci_primary = hi - lo;
	}
	double spr = *std::max_element(lnr.begin(), lnr.end()) - *std::min_element(lnr.begin(), lnr.end());
	out << "E6 spread_kT " << spr << " pass " << (spr <= 2.0) << "\n";

	// E1 two sides
	vector<string> sides;
	for(auto &r : runs) if(std::find(sides.begin(), sides.end(), r.side) == sides.end()) sides.push_back(r.side);
	if(sides.size() >= 2) {
		vector<vector<double>> ps;
		vector<double> sem;
		for(int sd = 0; sd < 2; sd++) {
			Set sub;
			sub.S = S;
			vector<int> bl;
			for(size_t i = 0; i < runs.size(); i++)
				if(runs[i].side == sides[sd]) { sub.runs.push_back(&runs[i]); sub.ids.push_back(all.ids[i]); bl.push_back(block[i]); }
			ps.push_back(sub.p());
			auto bm = boot(sub, bl, 100, [&](const vector<double> &pp) { return vector<double>{mean_state(pp)}; });
			vector<double> v;
			for(auto &x : bm) v.push_back(x[0]);
			sem.push_back(stddev(v));
		}
		double z = std::fabs(mean_state(ps[0]) - mean_state(ps[1])) / std::max(std::hypot(sem[0], sem[1]), 1e-12);
		double d = ks(marginal(ps[0]), marginal(ps[1]));
		out << "E1 sides " << sides[0] << " " << sides[1] << " KS " << d << " z " << z << " pass " << (d <= 0.2 && z <= 2.0) << "\n";
	} else out << "E1 only one side pass 0\n";

	// E2 halves
	Set h0 = all, h1 = all;
	for(size_t i = 0; i < all.ids.size(); i++) {
		size_t n = all.ids[i].size();
		h0.ids[i] = vector<int>(all.ids[i].begin(), all.ids[i].begin() + n / 2);
		h1.ids[i] = vector<int>(all.ids[i].begin() + n / 2, all.ids[i].end());
	}
	vector<double> p0 = h0.p(), p1 = h1.p();
	auto bound_fun = [&](const vector<double> &pp) {
		double b = 0, t = 0;
		for(size_t s = 0; s < pp.size(); s++) { t += pp[s]; if(g_compval[s] >= primary) b += pp[s]; }
		return vector<double>{b / t};
	};
	auto stdb = [&](const Set &s) {
		auto bb = boot(s, block, 100, bound_fun);
		vector<double> v;
		for(auto &x : bb) v.push_back(x[0]);
		return stddev(v);
	};
	double sdiff = std::hypot(stdb(h0), stdb(h1));
	double f0 = bound_fun(p0)[0], f1 = bound_fun(p1)[0];
	double z2 = std::fabs(f1 - f0) / std::max(sdiff, 1e-12);
	out << "E2 bound_half1 " << f0 << " bound_half2 " << f1 << " sem_diff " << sdiff << " z " << z2 << " pass " << (z2 <= 2.0) << "\n";

	// E3 ESS on series thinned by 2 tau
	vector<double> ess(S, 0.0);
	double minlen = 1e300;
	for(size_t i = 0; i < runs.size(); i++) {
		int step = std::max((int) std::ceil(2 * runs[i].tau), 1);
		for(size_t k = 0; k < all.ids[i].size(); k += step) ess[all.ids[i][k]] += 1;
		minlen = std::min(minlen, (double) all.ids[i].size() / runs[i].tau);
	}
	double eb = 0, eu = 0;
	for(int s = 0; s < S; s++) (g_compval[s] >= primary ? eb : eu) += ess[s];
	out << "E3 ess";
	for(double v : ess) out << " " << v;
	out << "\nE3 ess_bound " << eb << " ess_unbound " << eu << " min_len_over_tau " << minlen << " pass " << (eb >= 50 && eu >= 50 && minlen >= 20) << "\n";

	// E4 CI width and plateau of the bootstrap error with block length
	vector<double> sems;
	for(int mult : {4, 8, 16}) {
		vector<int> bl;
		for(auto &r : runs) bl.push_back(std::max((int) std::ceil(mult * r.tau), 1));
		auto bb = boot(all, bl, 60, [&](const vector<double> &pp) { return vector<double>{std::log(ratio(pp, primary))}; });
		vector<double> v;
		for(auto &x : bb) v.push_back(x[0]);
		sems.push_back(stddev(v));
	}
	double plateau = *std::max_element(sems.begin(), sems.end()) / std::max(*std::min_element(sems.begin(), sems.end()), 1e-12);
	out << "E4 ci_width_kT " << ci_primary << " sem_4_8_16 " << sems[0] << " " << sems[1] << " " << sems[2] << " plateau_ratio " << plateau
		<< " pass " << (ci_primary <= 2.0 && plateau <= 1.3) << "\n";

	// E5 halves, MBAR vs WHAM on thinned samples
	double dhalf = 0;
	for(int s = 0; s < S; s++)
		if(ess[s] >= 30 && p0[s] > 0 && p1[s] > 0) {
			double m0 = *std::max_element(p0.begin(), p0.end()), m1 = *std::max_element(p1.begin(), p1.end());
			dhalf = std::max(dhalf, std::fabs(std::log(p0[s] / m0) - std::log(p1[s] / m1)));
		}
	// seed groups (all runs with the same seed, both sides): pairwise profile agreement on states with ESS >= 30
	vector<int> seeds;
	for(auto &r : runs) if(std::find(seeds.begin(), seeds.end(), r.seed) == seeds.end()) seeds.push_back(r.seed);
	vector<vector<double>> pseed;
	for(int sd : seeds) {
		Set g;
		g.S = S;
		for(size_t i = 0; i < runs.size(); i++)
			if(runs[i].seed == sd) { g.runs.push_back(&runs[i]); g.ids.push_back(all.ids[i]); }
		pseed.push_back(g.p());
	}
	double dseed = 0;
	for(size_t a = 0; a < pseed.size(); a++)
		for(size_t b = a + 1; b < pseed.size(); b++) {
			double ma = *std::max_element(pseed[a].begin(), pseed[a].end()), mb = *std::max_element(pseed[b].begin(), pseed[b].end());
			for(int s = 0; s < S; s++)
				if(ess[s] >= 30 && pseed[a][s] > 0 && pseed[b][s] > 0)
					dseed = std::max(dseed, std::fabs(std::log(pseed[a][s] / ma) - std::log(pseed[b][s] / mb)));
		}
	vector<int> ss, sr;
	Set thin = all;
	for(size_t i = 0; i < runs.size(); i++) {
		int step = std::max((int) std::ceil(2 * runs[i].tau), 1);
		vector<int> t;
		for(size_t k = 0; k < all.ids[i].size(); k += step) { t.push_back(all.ids[i][k]); ss.push_back(all.ids[i][k]); sr.push_back((int) i); }
		thin.ids[i] = t;
	}
	vector<double> pm = mbar(ss, sr, all.wmat()), pw = thin.p();
	double dmb = std::fabs(std::log(ratio(pm, primary)) - std::log(ratio(pw, primary)));
	out << "E5 max_dF_halves_kT " << dhalf << " max_dF_seed_groups_kT " << dseed << " dlnr_wham_vs_mbar_kT " << dmb << " overlap N/A pass " << (dhalf <= 2.0 && dseed <= 2.0 && dmb <= 0.5) << "\n";

	if(output == "-") std::cout << out.str();
	else {
		std::ofstream o(output);
		o << out.str();
	}
	return 0;
}
