/**
 * @file    UmbrellaExchange.cpp
 * @brief   See UmbrellaExchange.h for the algorithm.
 */

#include "UmbrellaExchange.h"

#include "oxDNAException.h"
#include "Utils.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace umbrex {

Rule rule_from_string(const std::string &name) {
	if(name == "metropolis") return Rule::METROPOLIS;
	if(name == "signflip") return Rule::SIGNFLIP;
	if(name == "always") return Rule::ALWAYS;
	if(name == "never") return Rule::NEVER;
	throw oxDNAException("Unknown umbrella-exchange rule '%s' (known: metropolis, signflip, always, never)", name.c_str());
}

std::string rule_to_string(Rule rule) {
	switch(rule) {
	case Rule::METROPOLIS:
		return "metropolis";
	case Rule::SIGNFLIP:
		return "signflip";
	case Rule::ALWAYS:
		return "always";
	default:
		return "never";
	}
}

Windows::Windows(std::vector<double> centers_, std::vector<double> stiffs_, double beta_) :
				centers(std::move(centers_)),
				stiffs(std::move(stiffs_)),
				beta(beta_) {
	if(centers.empty()) throw oxDNAException("Umbrella exchange: no windows given");
	if(stiffs.size() == 1) stiffs.assign(centers.size(), stiffs[0]);
	if(stiffs.size() != centers.size()) throw oxDNAException("Umbrella exchange: %d stiffnesses for %d windows (give one or one per window)", (int) stiffs.size(), (int) centers.size());
	for(double k : stiffs) {
		if(!(k > 0.)) throw oxDNAException("Umbrella exchange: all stiffnesses must be positive");
	}
	if(!(beta > 0.)) throw oxDNAException("Umbrella exchange: beta must be positive");
}

double Windows::energy(int w, double s) const {
	double d = s - centers[w];
	return 0.5 * stiffs[w] * d * d;
}

double Windows::delta(int wa, int wb, double sa, double sb) const {
	return beta * (energy(wa, sb) + energy(wb, sa) - energy(wa, sa) - energy(wb, sb));
}

double Windows::energy(int w, const std::vector<double> &d) const {
	double e = 0.;
	for(double x : d) e += energy(w, x);
	return e;
}

double Windows::delta(int wa, int wb, const std::vector<double> &da, const std::vector<double> &db) const {
	return beta * (energy(wa, db) + energy(wb, da) - energy(wa, da) - energy(wb, db));
}

std::string Windows::signature() const {
	std::string sig = Utils::sformat("beta=%.12g;", beta);
	for(int w = 0; w < size(); w++) {
		sig += Utils::sformat("%.12g:%.12g;", centers[w], stiffs[w]);
	}
	return sig;
}

double accept_probability(double delta, Rule rule) {
	switch(rule) {
	case Rule::METROPOLIS:
		return delta <= 0. ? 1. : std::exp(-delta);
	case Rule::SIGNFLIP:
		return delta >= 0. ? 1. : std::exp(delta);
	case Rule::ALWAYS:
		return 1.;
	default:
		return 0.;
	}
}

std::vector<std::pair<int, int>> window_pairs(int n_windows, long long block) {
	std::vector<std::pair<int, int>> pairs;
	for(int w = (int) (block % 2); w < n_windows - 1; w += 2) {
		pairs.emplace_back(w, w + 1);
	}
	return pairs;
}

static uint64_t splitmix64(uint64_t &state) {
	uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

std::vector<double> block_uniforms(uint64_t seed, long long block, int n) {
	// mix (seed, tag, block) into one state; every number then comes from one splitmix64 step
	uint64_t state = seed * 0xD1B54A32D192ED03ULL + 7919ULL;
	splitmix64(state);
	state ^= (uint64_t) block * 0x8CB92BA72F3D8DD7ULL;
	splitmix64(state);
	std::vector<double> u(n);
	for(int i = 0; i < n; i++) {
		u[i] = (double) (splitmix64(state) >> 11) * (1.0 / 9007199254740992.0); // 53 random bits
	}
	return u;
}

ExchangeStats::ExchangeStats(int n_windows_, int n_replicas) :
				n_windows(n_windows_) {
	int npairs = std::max(n_windows_ - 1, 0);
	attempts.assign(npairs, 0);
	accepts.assign(npairs, 0);
	sum_exp_neg_delta.assign(npairs, 0.);
	last_end.assign(n_replicas, 0);
	end_to_end.assign(n_replicas, 0);
}

void ExchangeStats::record(const SwapRecord &swap) {
	int pair = swap.window_a;
	attempts[pair]++;
	accepts[pair] += swap.accepted ? 1 : 0;
	sum_exp_neg_delta[pair] += swap.delta > -700. ? std::exp(-swap.delta) : INFINITY;
}

void ExchangeStats::update_ends(const std::vector<int> &assign) {
	for(size_t r = 0; r < assign.size(); r++) {
		int end = assign[r] == 0 ? 1 : (assign[r] == n_windows - 1 ? 2 : 0);
		if(end != 0 && end != last_end[r]) {
			if(last_end[r] != 0) end_to_end[r]++;
			last_end[r] = end;
		}
	}
}

double ExchangeStats::acceptance(int pair) const {
	return attempts[pair] > 0 ? (double) accepts[pair] / attempts[pair] : NAN;
}

double ExchangeStats::swap_identity(int pair) const {
	return attempts[pair] > 0 ? sum_exp_neg_delta[pair] / attempts[pair] : NAN;
}

std::string ExchangeStats::to_text() const {
	std::ostringstream out;
	out.precision(17);
	out << n_windows << " " << last_end.size() << "\n";
	for(size_t p = 0; p < attempts.size(); p++) {
		out << attempts[p] << " " << accepts[p] << " " << sum_exp_neg_delta[p] << "\n";
	}
	for(size_t r = 0; r < last_end.size(); r++) {
		out << last_end[r] << " " << end_to_end[r] << "\n";
	}
	return out.str();
}

ExchangeStats ExchangeStats::from_text(const std::string &text) {
	std::istringstream in(text);
	int nw, nr;
	if(!(in >> nw >> nr)) throw oxDNAException("Umbrella exchange: malformed statistics block in the checkpoint");
	ExchangeStats st(nw, nr);
	for(size_t p = 0; p < st.attempts.size(); p++) {
		if(!(in >> st.attempts[p] >> st.accepts[p] >> st.sum_exp_neg_delta[p])) throw oxDNAException("Umbrella exchange: malformed statistics block in the checkpoint");
	}
	for(int r = 0; r < nr; r++) {
		if(!(in >> st.last_end[r] >> st.end_to_end[r])) throw oxDNAException("Umbrella exchange: malformed statistics block in the checkpoint");
	}
	return st;
}

std::vector<int> exchange_step(const Windows &windows, const std::vector<int> &assign, const std::vector<std::vector<double>> &cvs, long long block,
		uint64_t seed, Rule rule, ExchangeStats *stats, bool active, std::vector<SwapRecord> *swaps) {
	int n_win = windows.size();
	if(assign.size() != cvs.size() || (int) assign.size() != n_win) throw oxDNAException("Umbrella exchange: need one replica per window (%d replicas, %d CVs, %d windows)", (int) assign.size(), (int) cvs.size(), n_win);
	std::vector<int> rep_in_win(n_win, -1);
	for(int r = 0; r < n_win; r++) {
		if(assign[r] < 0 || assign[r] >= n_win || rep_in_win[assign[r]] != -1) throw oxDNAException("Umbrella exchange: the assignment is not a permutation of the windows");
		rep_in_win[assign[r]] = r;
	}

	std::vector<int> result = assign;
	if(!active) return result;

	auto pairs = window_pairs(n_win, block);
	std::vector<double> u = block_uniforms(seed, block, (int) pairs.size());
	for(size_t k = 0; k < pairs.size(); k++) {
		int wa = pairs[k].first, wb = pairs[k].second;
		int i = rep_in_win[wa], j = rep_in_win[wb];
		SwapRecord rec;
		rec.window_a = wa;
		rec.window_b = wb;
		rec.replica_a = i;
		rec.replica_b = j;
		rec.delta = windows.delta(wa, wb, cvs[i], cvs[j]);
		rec.p_accept = accept_probability(rec.delta, rule);
		rec.accepted = u[k] < rec.p_accept;
		if(rec.accepted) {
			result[i] = wb;
			result[j] = wa;
			rep_in_win[wa] = j;
			rep_in_win[wb] = i;
		}
		if(stats != nullptr) stats->record(rec);
		if(swaps != nullptr) swaps->push_back(rec);
	}
	if(stats != nullptr) stats->update_ends(result);
	return result;
}

std::vector<int> exchange_step(const Windows &windows, const std::vector<int> &assign, const std::vector<double> &cvs, long long block,
		uint64_t seed, Rule rule, ExchangeStats *stats, bool active, std::vector<SwapRecord> *swaps) {
	std::vector<std::vector<double>> v;
	for(double x : cvs) v.push_back( { x });
	return exchange_step(windows, assign, v, block, seed, rule, stats, active, swaps);
}

std::string symmetric_mutual_traps_text(const std::vector<std::pair<int, int>> &pairs, double stiff, double r0, bool pbc, const std::string &group_name, const std::string &id_prefix) {
	if(pairs.empty()) throw oxDNAException("A joint restraint needs at least one pair");
	std::string out;
	for(size_t i = 0; i < pairs.size(); i++) {
		out += symmetric_mutual_trap_text(pairs[i].first, pairs[i].second, stiff, r0, pbc, group_name, Utils::sformat("%s%d", id_prefix.c_str(), (int) i));
	}
	return out;
}

std::string symmetric_mutual_trap_text(int p, int q, double stiff, double r0, bool pbc, const std::string &group_name, const std::string &id_prefix) {
	if(p == q) throw oxDNAException("A distance restraint needs two different particles");
	if(!(stiff > 0.) || r0 < 0.) throw oxDNAException("Restraint: stiff must be positive and r0 non-negative");
	std::string out;
	const int pairs[2][2] = { { p, q }, { q, p } };
	const char *tags[2] = { "a", "b" };
	for(int e = 0; e < 2; e++) {
		out += Utils::sformat("{\n\ttype = mutual_trap\n\tgroup_name = %s\n\tid = %s_%s\n\tparticle = %d\n\tref_particle = %d\n\tstiff = %.12g\n\tr0 = %.12g\n\tPBC = %d\n\trate = 0\n\tstiff_rate = 0\n}\n\n",
				group_name.c_str(), id_prefix.c_str(), tags[e], pairs[e][0], pairs[e][1], stiff, r0, pbc ? 1 : 0);
	}
	return out;
}

}
