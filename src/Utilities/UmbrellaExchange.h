/**
 * @file    UmbrellaExchange.h
 * @brief   Rules of replica-exchange umbrella sampling ("window exchange"): no MPI, no simulation backend.
 *
 * Algorithm. R replicas share one Hamiltonian and differ only by a harmonic restraint on a scalar collective variable s,
 *     U_w(s) = k_w (s - c_w)^2 / 2          (window w has centre c_w and stiffness k_w).
 * After a block of dynamics every replica reports its s. A swap of the windows of replica i (window a, value s_i) and replica j
 * (window b, value s_j) is accepted with probability min(1, exp(-Delta)),
 *     Delta = beta [U_a(s_j) + U_b(s_i) - U_a(s_i) - U_b(s_j)] .
 * Only the restraint energies enter, because the unbiased energies of the two replicas cancel. Adjacent window pairs (w, w+1) are
 * attempted with alternating parity (pairs starting at an even window on even blocks, at an odd window on odd blocks).
 *
 * Every rank evaluates the same decisions from the same inputs: the uniform numbers of block b come from a stateless stream
 * seeded by (seed, b), so no decision has to be communicated and a restart needs no random-number state.
 *
 * Joint restraint of several distances. With m > 1 restrained pairs the window energy is the sum over the pairs,
 *     U_w(d_1..d_m) = k_w sum_i (d_i - c_w)^2 / 2 ,
 * and every replica reports the vector (d_1..d_m); Delta is built from the same energies. m = 1 is the single-distance case above.
 *
 * The class mirrors examples/OXPY_UMBREX/umbrex_core.py, which is the reference implementation (tests compare both).
 * The random stream differs from numpy's (splitmix64 here); the statistics are equivalent, the numbers are not identical.
 */

#ifndef UMBRELLAEXCHANGE_H_
#define UMBRELLAEXCHANGE_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace umbrex {

/// Acceptance rules. SIGNFLIP is deliberately wrong (negative control of the tests), ALWAYS and NEVER are for tests and for independent windows.
enum class Rule {
	METROPOLIS, SIGNFLIP, ALWAYS, NEVER
};

Rule rule_from_string(const std::string &name);
std::string rule_to_string(Rule rule);

/// Harmonic windows at inverse temperature beta (1/kT in simulation units).
struct Windows {
	std::vector<double> centers;
	std::vector<double> stiffs;
	double beta = 1.0;

	Windows() = default;
	/// A single stiffness is repeated for every window. Throws oxDNAException on inconsistent or non-positive input.
	Windows(std::vector<double> centers_, std::vector<double> stiffs_, double beta_);

	int size() const {
		return (int) centers.size();
	}
	double energy(int w, double s) const;
	double delta(int wa, int wb, double sa, double sb) const;
	/// joint restraint of several distances: energy and Delta of the vectors d (one entry per restrained pair)
	double energy(int w, const std::vector<double> &d) const;
	double delta(int wa, int wb, const std::vector<double> &da, const std::vector<double> &db) const;
	/// A string that identifies the window set (used to refuse a restart with different windows).
	std::string signature() const;
};

double accept_probability(double delta, Rule rule);

/// Adjacent window pairs (w, w+1) attempted at `block` (blocks count from 1).
std::vector<std::pair<int, int>> window_pairs(int n_windows, long long block);

/// Uniform numbers in [0, 1) of the stateless stream of (seed, block): splitmix64 with a mixed seed.
std::vector<double> block_uniforms(uint64_t seed, long long block, int n);

/// One attempted swap.
struct SwapRecord {
	int window_a, window_b;     ///< windows of the pair
	int replica_a, replica_b;   ///< replicas that were in them
	double delta, p_accept;
	bool accepted;
};

/// Swap statistics; identical on every rank because all ranks take the same decisions.
class ExchangeStats {
public:
	ExchangeStats() = default;
	ExchangeStats(int n_windows, int n_replicas);

	void record(const SwapRecord &swap);
	/// Track the visits of each replica to the two end windows (window-space round trips).
	void update_ends(const std::vector<int> &assign);

	double acceptance(int pair) const;
	/// mean of exp(-Delta) over the attempts of a pair; equals 1 in equilibrium (swap identity), flags a wrong rule.
	double swap_identity(int pair) const;

	std::vector<long long> attempts, accepts;
	std::vector<double> sum_exp_neg_delta;
	std::vector<int> last_end;               ///< 0 none, 1 bottom window, 2 top window
	std::vector<long long> end_to_end;       ///< traversals bottom<->top per replica
	int n_windows = 0;

	std::string to_text() const;
	static ExchangeStats from_text(const std::string &text);
};

/**
 * One exchange stage. assign[r] is the window of replica r, cvs[r] its CV. Returns the new assignment and, if `swaps` is not null,
 * appends the attempted swaps. With active == false nothing happens (independent equilibration blocks).
 * Throws if assign is not a permutation of the windows.
 */
std::vector<int> exchange_step(const Windows &windows, const std::vector<int> &assign, const std::vector<double> &cvs, long long block,
		uint64_t seed, Rule rule, ExchangeStats *stats, bool active, std::vector<SwapRecord> *swaps);

/// the same with m restrained distances per replica: cvs[r] is the vector of replica r
std::vector<int> exchange_step(const Windows &windows, const std::vector<int> &assign, const std::vector<std::vector<double>> &cvs, long long block,
		uint64_t seed, Rule rule, ExchangeStats *stats, bool active, std::vector<SwapRecord> *swaps);

/// External-force text of a joint restraint of several pairs (symmetric trap pairs with the same stiffness and r0): the sum of the single-pair texts.
std::string symmetric_mutual_traps_text(const std::vector<std::pair<int, int>> &pairs, double stiff, double r0, bool pbc, const std::string &group_name, const std::string &id_prefix);

/// External-force text of a distance restraint of particles p and q: ALWAYS two mutual_trap entries (p->q and q->p) with equal stiff and r0.
/// A one-sided trap is wrong in MC/VMMC and non-conservative in MD, so there is no function that writes a single entry.
std::string symmetric_mutual_trap_text(int p, int q, double stiff, double r0, bool pbc, const std::string &group_name, const std::string &id_prefix);

}

#endif /* UMBRELLAEXCHANGE_H_ */
