/**
 * @file    FFSStats.cpp
 */
#include "FFSStats.h"
#include "FFSCommon.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>

namespace oxffs {

namespace {

const double NaN = std::nan("");

double mean(const std::vector<double> &v) {
	double s = 0.;
	for(double x : v) s += x;
	return s / v.size();
}

double stddev(const std::vector<double> &v, int ddof) {
	double m = mean(v), s = 0.;
	for(double x : v) s += (x - m) * (x - m);
	return std::sqrt(s / (v.size() - ddof));
}

bool is_type(const Json &r, const char *t) {
	return r.get("type").is_string() && r.get("type").as_string() == t;
}

bool flag(const Json &r, const char *k) {
	return r.get(k).type() == Json::BOOL && r.get(k).as_bool();
}

}

Json flux_estimate(const std::vector<std::vector<Json> > &walker_records) {
	struct PerWalker {
		long long n, T;
		std::vector<const Json *> cyc;
		double cpu;
	};
	std::vector<PerWalker> per;
	for(auto &recs : walker_records) {
		PerWalker w { 0, 0, {}, 0. };
		long long tail = 0, inc = 0;
		for(auto &r : recs) {
			if(is_type(r, "cycle") && !flag(r, "incomplete")) w.cyc.push_back(&r);
			else if(is_type(r, "tail")) tail += r.get("t_f").as_int();
			else if(is_type(r, "cycle")) inc += r.get("t_f").as_int() + r.get("t_b").as_int();
			if(r.has("cpu")) w.cpu += r.get("cpu").as_double();
		}
		long long T = tail + inc;
		for(auto c : w.cyc) T += c->get("t_f").as_int() + c->get("t_b").as_int();
		w.n = (long long) w.cyc.size();
		w.T = T;
		per.push_back(w);
	}
	long long N = 0, T = 0;
	double cpu = 0.;
	for(auto &p : per) {
		N += p.n;
		T += p.T;
		cpu += p.cpu;
	}
	Json out = Json::object();
	out["n_cross"] = Json(N);
	out["T_steps"] = Json(T);
	out["n_walkers"] = Json((long long) per.size());
	out["cpu_s"] = Json(cpu);
	if(T == 0) {
		out["flux"] = Json(NaN);
		return out;
	}
	double flux = (double) N / (double) T;
	out["flux"] = Json(flux);
	long long b_hits = 0;
	for(auto &p : per) {
		for(auto c : p.cyc) {
			if(flag(*c, "b_hit")) b_hits++;
		}
	}
	out["b_hits"] = Json(b_hits);
	if(N == 0) {
		out["flux_upper95"] = Json(3.0 / (double) T);
		out["se_walkers"] = Json(NaN);
		out["se_renewal"] = Json(NaN);
		return out;
	}
	Json fpw = Json::array();
	for(auto &p : per) fpw.push_back(Json(p.T ? (double) p.n / (double) p.T : NaN));
	out["flux_per_walker"] = fpw;

	size_t W = per.size();
	if(W >= 3) {
		std::vector<double> jk;
		for(auto &p : per) jk.push_back((double) (N - p.n) / (double) (T - p.T));
		double m = mean(jk), s = 0.;
		for(double x : jk) s += (x - m) * (x - m);
		out["se_walkers"] = Json(std::sqrt((double) (W - 1) / W * s));
	}
	else out["se_walkers"] = Json(NaN);

	std::vector<double> bmN, bmT;
	for(auto &p : per) {
		size_t nb = p.cyc.size() / 10;
		for(size_t b = 0; b < nb; b++) {
			double t = 0.;
			for(size_t k = b * 10; k < (b + 1) * 10; k++) t += p.cyc[k]->get("t_f").as_int() + p.cyc[k]->get("t_b").as_int();
			bmN.push_back(10.);
			bmT.push_back(t);
		}
	}
	if(bmT.size() >= 5) {
		double sN = 0., sT = 0.;
		for(size_t i = 0; i < bmT.size(); i++) {
			sN += bmN[i];
			sT += bmT[i];
		}
		double f = sN / sT, ss = 0.;
		for(size_t i = 0; i < bmT.size(); i++) {
			double resid = bmN[i] - f * bmT[i];
			ss += resid * resid;
		}
		double nbk = (double) bmT.size();
		out["se_renewal"] = Json(std::sqrt(nbk / (nbk - 1) * ss) / sT);
	}
	else out["se_renewal"] = Json(NaN);
	return out;
}

std::vector<Json> flux_pool(const std::vector<std::vector<Json> > &walker_records) {
	std::vector<Json> pool;
	for(auto &recs : walker_records) {
		for(auto &r : recs) {
			if(is_type(r, "cycle") && !flag(r, "incomplete")) pool.push_back(r.get("cross"));
		}
	}
	return pool;
}

std::vector<Json> stage_trials_planned(const std::vector<Json> &trials, long long n_trials) {
	std::map<long long, const Json *> seen;
	for(auto &r : trials) {
		long long t = r.get("t").as_int();
		if(t < n_trials && !seen.count(t)) seen[t] = &r;
	}
	std::vector<Json> out;
	for(auto &kv : seen) out.push_back(*kv.second);
	return out;
}

std::vector<Json> stage_pool(const std::vector<Json> &trials) {
	std::map<long long, const Json *> seen;
	for(auto &r : trials) {
		if(r.get("outcome").as_string() == "success") {
			long long t = r.get("t").as_int();
			if(!seen.count(t)) seen[t] = &r;
		}
	}
	std::vector<Json> pool;
	for(auto &kv : seen) pool.push_back(kv.second->get("handle"));
	return pool;
}

Json stage_estimate(const std::vector<Json> &trials, size_t n_pool, int n_boot, unsigned long long seed) {
	size_t n = trials.size();
	long long s = 0, to = 0, steps = 0;
	double cpu = 0.;
	for(auto &r : trials) {
		const std::string &o = r.get("outcome").as_string();
		if(o == "success") s++;
		else if(o == "timeout") to++;
		steps += r.get("steps").as_int();
		if(r.has("cpu")) cpu += r.get("cpu").as_double();
	}
	Json out = Json::object();
	out["n_trials"] = Json((long long) n);
	out["n_success"] = Json(s);
	out["n_timeout"] = Json(to);
	out["steps"] = Json(steps);
	out["cpu_s"] = Json(cpu);
	out["n_pool"] = Json((long long) n_pool);
	if(n == 0) {
		out["P"] = Json(NaN);
		return out;
	}
	double P = (double) s / n;
	out["P"] = Json(P);
	out["P_upper"] = Json((double) (s + to) / n);
	out["se_binom"] = Json(std::sqrt(P * (1 - P) / n));

	std::vector<double> nc(n_pool, 0.), sc(n_pool, 0.);
	for(auto &r : trials) {
		size_t c = (size_t) r.get("c").as_int();
		if(c >= n_pool) continue;
		nc[c] += 1;
		if(r.get("outcome").as_string() == "success") sc[c] += 1;
	}
	std::vector<size_t> used;
	for(size_t c = 0; c < n_pool; c++) {
		if(nc[c] > 0) used.push_back(c);
	}
	out["n_confs_used"] = Json((long long) used.size());
	if(used.size() >= 5) {
		Rng rng(seed);
		std::vector<double> Pb(n_boot);
		for(int b = 0; b < n_boot; b++) {
			double N = 0., S = 0.;
			for(size_t k = 0; k < used.size(); k++) {
				size_t c = used[rng.below(used.size())];
				N += nc[c];
				S += sc[c];
			}
			Pb[b] = S / N;
		}
		out["se_boot"] = Json(stddev(Pb, 1));
	}
	else out["se_boot"] = Json(NaN);
	if(used.size() > 1) {
		std::vector<double> fr;
		for(auto c : used) fr.push_back(sc[c] / nc[c]);
		out["P_per_conf_spread"] = Json(stddev(fr, 0));
	}
	else out["P_per_conf_spread"] = Json(NaN);
	return out;
}

std::pair<double, double> rate_from_parts(double flux, const std::vector<double> &P, double flux_se, const std::vector<double> &P_se) {
	if(!std::isfinite(flux)) return { NaN, NaN };
	double prod = 1.;
	for(double p : P) {
		if(!std::isfinite(p)) return { NaN, NaN };
		prod *= p;
	}
	double rate = flux * prod;
	if(rate == 0) return { 0., NaN };
	double rel2 = 0.;
	if(std::isfinite(flux_se)) rel2 += (flux_se / flux) * (flux_se / flux);
	for(size_t i = 0; i < P.size() && i < P_se.size(); i++) {
		if(std::isfinite(P_se[i]) && P[i] > 0) rel2 += (P_se[i] / P[i]) * (P_se[i] / P[i]);
	}
	return { rate, rate * std::sqrt(rel2) };
}

Json combine_replicas(const std::vector<double> &rates) {
	std::vector<double> r;
	for(double x : rates) {
		if(std::isfinite(x) && x > 0) r.push_back(x);
	}
	Json out = Json::object();
	out["n_rep"] = Json((long long) r.size());
	Json all = Json::array();
	for(double x : rates) all.push_back(Json(x));
	out["rates"] = all;
	if(r.empty()) return out;
	std::vector<double> lr;
	for(double x : r) lr.push_back(std::log(x));
	out["mean"] = Json(mean(r));
	out["geo_mean"] = Json(std::exp(mean(lr)));
	if(r.size() >= 2) {
		out["se"] = Json(stddev(r, 1) / std::sqrt((double) r.size()));
		out["rel_spread"] = Json(stddev(r, 1) / mean(r));
		out["log_sd"] = Json(stddev(lr, 1));
	}
	return out;
}

Json committor_analysis(const std::vector<Json> &shots, int n_mc, unsigned long long seed, int min_shots) {
	std::map<long long, std::pair<long long, long long> > by; // conf -> (B, A)
	for(auto &r : shots) {
		const std::string &o = r.get("outcome").as_string();
		if(o == "A" || o == "B") {
			auto &e = by[r.get("c").as_int()];
			if(o == "B") e.first++;
			else e.second++;
		}
	}
	std::vector<double> nB, n;
	for(auto &kv : by) {
		nB.push_back((double) kv.second.first);
		n.push_back((double) (kv.second.first + kv.second.second));
	}
	Json out = Json::object();
	double nmin = n.empty() ? 0. : *std::min_element(n.begin(), n.end());
	out["n_confs"] = Json((long long) by.size());
	out["shots_per_conf_min"] = Json((long long) nmin);
	if(by.size() < 5 || nmin < min_shots) {
		out["verdict"] = Json("insufficient data");
		return out;
	}
	double sB = 0., sN = 0.;
	for(size_t i = 0; i < n.size(); i++) {
		sB += nB[i];
		sN += n[i];
	}
	double p = sB / sN;
	out["p_mean"] = Json(p);
	Json ppc = Json::array();
	double in_range = 0.;
	std::vector<double> pc;
	for(size_t i = 0; i < n.size(); i++) {
		pc.push_back(nB[i] / n[i]);
		ppc.push_back(Json(pc.back()));
		if(pc.back() >= 0.2 && pc.back() <= 0.8) in_range += 1.;
	}
	out["p_per_conf"] = ppc;
	out["frac_in_0.2_0.8"] = Json(in_range / n.size());
	if(p <= 0 || p >= 1) {
		out["verdict"] = Json("degenerate (all shots end in one state)");
		out["p_value"] = Json(NaN);
		return out;
	}
	double chi = 0.;
	for(size_t i = 0; i < n.size(); i++) chi += n[i] * (pc[i] - p) * (pc[i] - p);
	chi /= p * (1 - p);
	Rng rng(seed);
	std::vector<std::binomial_distribution<int> > dist;
	for(double ni : n) dist.emplace_back((int) ni, p);
	long long ge = 0;
	for(int m = 0; m < n_mc; m++) {
		double nul = 0.;
		for(size_t i = 0; i < n.size(); i++) {
			double sim = dist[i](rng.gen()) / n[i];
			nul += n[i] * (sim - p) * (sim - p);
		}
		nul /= p * (1 - p);
		if(nul >= chi) ge++;
	}
	double pval = (double) (ge + 1) / (n_mc + 1);
	out["chi2"] = Json(chi);
	out["df"] = Json((long long) n.size() - 1);
	out["p_value"] = Json(pval);
	out["coordinate_sufficient"] = Json(pval >= 0.01);
	out["verdict"] = Json(pval >= 0.01 ? "coordinate sufficient (homogeneous committor)" : "coordinate not sufficient");
	return out;
}

}
