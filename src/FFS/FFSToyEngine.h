/**
 * @file    FFSToyEngine.h
 *
 * Lattice toy chain with an exact FFS solution (C++ port of utils/ffs/toy_chain.py), used to validate the driver.
 *
 * State (x, y): x = 0..L is the reaction coordinate on a double-well profile, y in {0, 1} a hidden variable that raises
 * the barrier by `coupling` when y = 1 and flips on a time scale set by p_y. One step: with probability 1 - p_y attempt
 * x -> x +- 1 (Metropolis, reflecting walls), with probability p_y attempt y -> 1 - y (Metropolis). The chain is
 * reversible with pi(x, y) ~ exp(-U(x, y)); the exact flux, stage probabilities and rate are computed by the Python
 * module (toy_chain.ToyChain.exact_ffs) and quoted in docs/source/ffs_tool.md and in test/FFS.
 *
 * Stop conditions: "A" (x <= xA), "L0" ... "Ln" (x >= level_i) and "NL0" (x < level_0, only used by the wrong-rule
 * negative control). The step probabilities are tabulated once; a step draws one uniform number u and moves x up if
 * u < p_up, down if u < p_up + p_dn, flips y if u < p_up + p_dn + p_flip, exactly as in the Python simulator.
 */
#ifndef FFSTOYENGINE_H_
#define FFSTOYENGINE_H_

#include "FFSCommon.h"

namespace oxffs {

struct ToyParameters {
	int L = 30;
	double barrier = 7.0;
	double coupling = 3.0;
	double p_y = 0.02;
	int xA = 8;
	std::vector<int> levels = { 11, 13, 15, 17, 20 };
	double width = 3.0;
	double shift = 3.0;
};

class ToyEngine: public Engine {
public:
	explicit ToyEngine(const ToyParameters &p);

	RunResult run(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh) override;
	State load(const Json &handle) override;
	Json persist(const State &state, const std::string &key) override;

	const ToyParameters &parameters() const { return _p; }

private:
	enum Kind { KIND_A, KIND_LEVEL, KIND_NL0 };
	struct Stop {
		Kind kind;
		int level;
	};
	Stop _stop(const std::string &name) const;

	ToyParameters _p;
	std::vector<double> _p_up, _p_dn, _p_flip; // indexed by 2 * x + y
};

}

#endif /* FFSTOYENGINE_H_ */
