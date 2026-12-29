/**
 * @file    FFSToyEngine.cpp
 */
#include "FFSToyEngine.h"
#include "../Utilities/oxDNAException.h"

#include <cmath>

namespace oxffs {

ToyEngine::ToyEngine(const ToyParameters &p) :
				_p(p) {
	if(p.L < 12 || p.xA < 1 || p.levels.empty()) throw oxDNAException("ToyEngine: invalid parameters");
	std::vector<double> U(2 * (p.L + 1));
	double mid = p.L / 2.0;
	for(int x = 0; x <= p.L; x++) {
		double t = (x - mid) / (mid - 5.0);
		double u = p.barrier * (1.0 - t * t) * (1.0 - t * t);
		double c = p.coupling * std::exp(-std::pow((x - mid - p.shift) / p.width, 2));
		U[2 * x] = u;
		U[2 * x + 1] = u + c;
	}
	_p_up.assign(2 * (p.L + 1), 0.);
	_p_dn.assign(2 * (p.L + 1), 0.);
	_p_flip.assign(2 * (p.L + 1), 0.);
	for(int x = 0; x <= p.L; x++) {
		for(int y = 0; y < 2; y++) {
			int s = 2 * x + y;
			if(x < p.L) _p_up[s] = (1 - p.p_y) * 0.5 * std::min(1.0, std::exp(-(U[2 * (x + 1) + y] - U[s])));
			if(x > 0) _p_dn[s] = (1 - p.p_y) * 0.5 * std::min(1.0, std::exp(-(U[2 * (x - 1) + y] - U[s])));
			_p_flip[s] = p.p_y * std::min(1.0, std::exp(-(U[2 * x + 1 - y] - U[s])));
		}
	}
}

ToyEngine::Stop ToyEngine::_stop(const std::string &name) const {
	if(name == "A") return { KIND_A, _p.xA };
	if(name == "NL0") return { KIND_NL0, _p.levels[0] };
	if(name.size() > 1 && name[0] == 'L') {
		size_t i = (size_t) std::atoi(name.c_str() + 1);
		if(i < _p.levels.size()) return { KIND_LEVEL, _p.levels[i] };
	}
	throw oxDNAException("ToyEngine: unknown stop condition '%s'", name.c_str());
}

RunResult ToyEngine::run(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool) {
	double t0 = process_cpu_seconds();
	Rng rng(seed);
	int x = (int) (*start)[0];
	int y = (int) (*start)[1];
	std::vector<Stop> preds;
	for(auto &n : stops) preds.push_back(_stop(n));

	RunResult res;
	long long steps = 0;
	while(steps < max_steps) {
		steps++;
		double u = rng.uniform();
		int s = 2 * x + y;
		double pu = _p_up[s], pd = _p_dn[s], pf = _p_flip[s];
		if(u < pu) x++;
		else if(u < pu + pd) x--;
		else if(u < pu + pd + pf) y = 1 - y;
		for(size_t k = 0; k < preds.size(); k++) {
			bool hit = false;
			switch(preds[k].kind) {
			case KIND_A: hit = x <= preds[k].level; break;
			case KIND_LEVEL: hit = x >= preds[k].level; break;
			case KIND_NL0: hit = x < preds[k].level; break;
			}
			if(hit) {
				res.event = stops[k];
				goto done;
			}
		}
	}
	done:
	res.steps = steps;
	res.state = std::make_shared<const std::vector<double> >(std::vector<double> { (double) x, (double) y });
	res.cpu_s = process_cpu_seconds() - t0;
	return res;
}

State ToyEngine::load(const Json &handle) {
	if(!handle.is_array() || handle.size() != 2) throw oxDNAException("ToyEngine: a handle must be [x, y], got %s", handle.dump().c_str());
	int x = (int) handle[0].as_int(), y = (int) handle[1].as_int();
	if(x < 0 || x > _p.L || (y != 0 && y != 1)) throw oxDNAException("ToyEngine: state (%d, %d) is outside the lattice", x, y);
	return std::make_shared<const std::vector<double> >(std::vector<double> { (double) x, (double) y });
}

Json ToyEngine::persist(const State &state, const std::string &) {
	Json h = Json::array();
	h.push_back(Json((int) (*state)[0]));
	h.push_back(Json((int) (*state)[1]));
	return h;
}

}
