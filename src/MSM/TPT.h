/**
 * @file TPT.h
 *
 * Transition path theory for two sets A (source) and B (target) of a Markov chain
 * (Metzner, Schuette, Vanden-Eijnden 2009; Noe et al. 2009). Port of utils/enh_msm/tpt.py.
 * All state indices refer to the rows of the given transition matrix (use MSM::local_index
 * to map from the original labels).
 */
#ifndef MSM_TPT_H_
#define MSM_TPT_H_

#include "LinearAlgebra.h"

#include <vector>

namespace msm {

struct TPTResult {
	std::vector<double> q_plus;   ///< forward committor: P(hit B before A)
	std::vector<double> q_minus;  ///< backward committor: P(came from A rather than B)
	double flux = 0.;             ///< net reactive flux out of A (per lag)
	double rate = 0.;             ///< k_AB = flux / (lag_time * sum pi q-)
	double mfpt_tpt = 0.;         ///< 1 / k_AB
	double mfpt_hit = 0.;         ///< mean first passage time to B, weighted by pi on A
	double pi_a = 0., pi_b = 0.;
};

/// Committors; the backward one uses the time-reversed chain defined by pi.
void committors(const Matrix &t, const std::vector<double> &pi, const std::vector<int> &a, const std::vector<int> &b,
		std::vector<double> &q_plus, std::vector<double> &q_minus);

/// expected first passage time from every state to B (zero inside B)
std::vector<double> mfpt_to_set(const Matrix &t, const std::vector<int> &b, double lag_time);

TPTResult tpt_rates(const Matrix &t, const std::vector<double> &pi, const std::vector<int> &a, const std::vector<int> &b, double lag_time);

}

#endif /* MSM_TPT_H_ */
