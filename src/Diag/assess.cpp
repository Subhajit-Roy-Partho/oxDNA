/*
 * assess.cpp - see assess.h.
 */
#include "assess.h"

#include <algorithm>
#include <cmath>

namespace oxdiag {

Vec UmbrellaCell::bin_centers() const {
	Vec c(n_bins());
	for(size_t i = 0; i < c.size(); i++) {
		c[i] = 0.5 * (edges[i] + edges[i + 1]);
	}
	return c;
}

size_t UmbrellaCell::bin_index(double x) const {
	// numpy: searchsorted(edges, x, side="right") - 1, clipped to [0, n_bins - 1]
	const long pos = (long) (std::upper_bound(edges.begin(), edges.end(), x) - edges.begin()) - 1;
	return (size_t) std::min<long>(std::max<long>(pos, 0), (long) n_bins() - 1);
}

namespace {

/// Everything that depends on one set only (computed once, reused for the cell-level comparisons).
struct SetAnalysis {
	size_t burn = 0, K = 0;
	std::vector<size_t> t0;
	std::vector<bool> at_limit;
	Matrix X;                           // post-burn coordinates (rows = blocks)
	std::vector<std::vector<int> > idx; // per window: bin index series
	std::vector<TauResult> taus;
	Matrix counts, u;
	WhamResult wham;
	Vec thinned;
	std::vector<bool> used;
};

SetAnalysis analyse_set(const UmbrellaCell &cell, const UmbrellaSet &s, int threads) {
	SetAnalysis a;
	const ExchangeLog &log = s.log;
	const size_t nb = log.n_blocks, K = log.n_windows, B = cell.n_bins();
	a.K = K;
	a.t0.assign(K, 0);
	a.at_limit.assign(K, false);
	parallel_for(K, threads, [&](size_t k0, size_t k1) {
		for(size_t k = k0; k < k1; k++) {
			Vec series(nb);
			for(size_t b = 0; b < nb; b++) {
				series[b] = log.x(b, k);
			}
			const EquilResult e = detect_equilibration(series);
			a.t0[k] = e.t0;
			a.at_limit[k] = e.at_limit;
		}
	});
	a.burn = *std::max_element(a.t0.begin(), a.t0.end());
	const size_t n = nb - a.burn;
	a.X = Matrix(n, K);
	a.idx.assign(K, std::vector<int>(n));
	a.taus.resize(K);
	a.counts = Matrix(K, B);
	std::vector<Vec> series(K);
	for(size_t k = 0; k < K; k++) {
		series[k].resize(n);
		for(size_t b = 0; b < n; b++) {
			const double v = log.x(a.burn + b, k);
			a.X(b, k) = v;
			series[k][b] = v;
			const int bin = (int) cell.bin_index(v);
			a.idx[k][b] = bin;
			a.counts(k, (size_t) bin) += 1.;
		}
	}
	parallel_for(K, threads, [&](size_t k0, size_t k1) {
		for(size_t k = k0; k < k1; k++) {
			a.taus[k] = tau_int(series[k]);
		}
	});
	const Vec centers_b = cell.bin_centers();
	a.u = Matrix(K, B);
	const BiasFunction ub = harmonic_bias_function(cell.centers, cell.kappas);
	for(size_t k = 0; k < K; k++) {
		for(size_t b = 0; b < B; b++) {
			a.u(k, b) = ub((int) k, centers_b[b]);
		}
	}
	a.wham = wham(a.counts, a.u, nullptr, nullptr, 1e-10, threads);
	a.thinned.assign(B, 0.);
	for(size_t k = 0; k < K; k++) {
		const size_t stride = thin_stride(a.taus[k].tau);
		for(size_t b = 0; b < n; b += stride) {
			a.thinned[(size_t) a.idx[k][b]] += 1.;
		}
	}
	a.used.assign(B, false);
	for(size_t b = 0; b < B; b++) {
		a.used[b] = a.wham.p[b] >= cell.used_bin_mass;
	}
	return a;
}

Matrix counts_of_range(const SetAnalysis &a, size_t begin, size_t end, size_t n_bins) {
	Matrix c(a.K, n_bins);
	for(size_t k = 0; k < a.K; k++) {
		for(size_t b = begin; b < end; b++) {
			c(k, (size_t) a.idx[k][b]) += 1.;
		}
	}
	return c;
}

} // namespace

CellAssessment assess_cell(const UmbrellaCell &cell, int n_boot, unsigned long long seed, const Thresholds &th, int threads) {
	CellAssessment out;
	std::vector<SetAnalysis> an;
	for(size_t i = 0; i < cell.sets.size(); i++) {
		an.push_back(analyse_set(cell, cell.sets[i], threads));
	}
	const size_t K = an[0].K, B = cell.n_bins();
	const Vec q = cell.bin_centers();

	// ---- E1 (cell level): per window, first side against second side
	std::vector<std::string> sides;
	for(size_t i = 0; i < cell.sets.size(); i++) {
		if(std::find(sides.begin(), sides.end(), cell.sets[i].side) == sides.end()) {
			sides.push_back(cell.sets[i].side);
		}
	}
	std::sort(sides.begin(), sides.end());
	GateResults e1res;
	e1res.has_e1 = true;
	e1res.e1_seeds_recorded = true;
	for(size_t s = 0; s < sides.size(); s++) {
		int cnt = 0;
		for(size_t i = 0; i < cell.sets.size(); i++) {
			cnt += cell.sets[i].side == sides[s];
		}
		e1res.e1_n_starts.push_back(std::make_pair(sides[s], cnt));
	}
	for(size_t i = 0; i < cell.sets.size(); i++) {
		e1res.e1_seeds_recorded = e1res.e1_seeds_recorded && cell.sets[i].has_seed;
	}
	if(sides.size() == 2) {
		e1res.e1_windows.resize(K);
		parallel_for(K, threads, [&](size_t k0, size_t k1) {
			for(size_t k = k0; k < k1; k++) {
				std::vector<Vec> ga, gb;
				for(size_t i = 0; i < cell.sets.size(); i++) {
					Vec col(an[i].X.rows);
					for(size_t b = 0; b < col.size(); b++) {
						col[b] = an[i].X(b, k);
					}
					(cell.sets[i].side == sides[0] ? ga : gb).push_back(col);
				}
				const TwoSidedResult t = two_sided_test(ga, gb);
				e1res.e1_windows[k] = std::make_pair(t.z, t.ks);
			}
		});
	}

	// ---- per-set gates
	std::vector<double> qfs;
	for(size_t i = 0; i < cell.dg_offsets.size(); i++) {
		qfs.push_back(cell.q_fold + cell.dg_offsets[i]);
	}
	size_t ci_index = qfs.size();
	for(size_t i = 0; i < qfs.size(); i++) {
		if(qfs[i] == cell.q_fold) {
			ci_index = i;
		}
	}
	if(ci_index == qfs.size()) {
		qfs.push_back(cell.q_fold);
	}
	for(size_t si = 0; si < cell.sets.size(); si++) {
		const SetAnalysis &a = an[si];
		const UmbrellaSet &s = cell.sets[si];
		SetAssessment sa;
		sa.label = s.label;
		sa.burn = a.burn;
		sa.t0_per_window = a.t0;
		GateResults &r = sa.results;
		r = e1res;
		const size_t n = a.X.rows;

		// E2, E3, E4 (per window, threaded)
		std::vector<DriftResult> drift(K);
		std::vector<BlockResult> blocks(K);
		std::vector<BlockHistograms> bh(K);
		parallel_for(K, threads, [&](size_t k0, size_t k1) {
			for(size_t k = k0; k < k1; k++) {
				Vec col(n);
				for(size_t b = 0; b < n; b++) {
					col[b] = a.X(b, k);
				}
				drift[k] = drift_test(col);
				blocks[k] = block_average(col);
				bh[k] = block_histograms(a.idx[k], B, a.taus[k].tau);
			}
		});
		r.has_e2 = true;
		r.e2_burn_in_method = "chodera";
		for(size_t k = 0; k < K; k++) {
			r.e2_windows.push_back(std::make_pair(drift[k].drift_z, !a.at_limit[k]));
		}
		r.has_e3 = true;
		for(size_t k = 0; k < K; k++) {
			r.e3_windows.push_back(std::make_pair(a.taus[k].ess(), (double) a.taus[k].n / a.taus[k].tau));
			sa.tau_per_window.push_back(a.taus[k].tau);
			sa.ess_per_window.push_back(a.taus[k].ess());
		}
		for(size_t b = 0; b < B; b++) {
			if(a.used[b]) {
				r.e3_bin_counts.push_back(a.thinned[b]);
			}
		}
		r.has_e4 = true;
		for(size_t k = 0; k < K; k++) {
			r.e4_plateau.push_back(blocks[k].plateau);
			sa.block_plateau.push_back(blocks[k].plateau);
		}
		const std::vector<BootstrapInterval> boot = bayesian_bootstrap_dg(bh, a.u, q, qfs, n_boot, seed + si, &a.wham.f, threads);
		sa.bootstrap_at_q_fold = boot[ci_index];
		r.e4_dg_ci_width.push_back(boot[ci_index].valid ? boot[ci_index].width : NAN);

		// E5
		const size_t h = n / 2;
		const WhamResult w1 = wham(counts_of_range(a, 0, h, B), a.u, nullptr, nullptr, 1e-10, threads);
		const WhamResult w2 = wham(counts_of_range(a, h, 2 * h, B), a.u, nullptr, nullptr, 1e-10, threads);
		std::vector<bool> mask(B);
		size_t nmask = 0;
		for(size_t b = 0; b < B; b++) {
			mask[b] = a.thinned[b] >= cell.bin_ess_min_for_profiles;
			nmask += mask[b];
		}
		r.has_e5 = true;
		r.e5_half_dF_max = nmask >= 2 ? profile_max_difference(w1.p, w2.p, mask) : NAN;
		Vec sib_vals;
		for(size_t j = 0; j < cell.sets.size(); j++) {
			if(j == si || cell.sets[j].side != s.side) {
				continue;
			}
			std::vector<bool> m2(B);
			size_t c2 = 0;
			for(size_t b = 0; b < B; b++) {
				m2[b] = mask[b] && an[j].thinned[b] >= cell.bin_ess_min_for_profiles;
				c2 += m2[b];
			}
			sib_vals.push_back(c2 >= 2 ? profile_max_difference(a.wham.p, an[j].wham.p, m2) : NAN);
		}
		if(!sib_vals.empty()) {
			r.e5_has_seed = true;
			double mx = NAN;
			for(size_t i = 0; i < sib_vals.size(); i++) {
				if(!std::isnan(sib_vals[i])) {
					mx = std::isnan(mx) ? sib_vals[i] : std::max(mx, sib_vals[i]);
				}
			}
			r.e5_seed_dF_max = mx;
		}
		std::vector<size_t> occ;
		const MbarResult mb = mbar_from_histograms(a.counts, a.u, occ, threads);
		Vec pm(B, 0.);
		const Vec uw = mb.unbiased_weights();
		for(size_t j = 0; j < occ.size(); j++) {
			pm[occ[j]] = uw[j];
		}
		sa.delta_g_defined = delta_g(a.wham.p, q, cell.q_fold, sa.delta_g);
		sa.delta_g_mbar_defined = delta_g(pm, q, cell.q_fold, sa.delta_g_mbar);
		r.e5_wham_mbar = (sa.delta_g_defined && sa.delta_g_mbar_defined) ? std::fabs(sa.delta_g - sa.delta_g_mbar) : NAN;
		const Matrix ov = mb.overlap_matrix();
		double omin = INFINITY;
		for(size_t k = 0; k + 1 < K; k++) {
			omin = std::min(omin, std::min(ov(k, k + 1), ov(k + 1, k)));
		}
		r.e5_overlap_min = K > 1 ? omin : NAN;

		// E6
		sa.scan = delta_g_scan(a.wham.p, q, cell.q_fold, cell.dg_offsets);
		r.has_e6 = true;
		r.e6_range = sa.scan.range;
		r.e6_all_defined = sa.scan.all_defined;
		r.e6_q_fold_from_structure = cell.q_fold_from_structure;

		// E7, E9 pass-through
		if(cell.has_committor) {
			r.has_committor = true;
			r.committor_adequate = cell.committor.adequate;
			r.committor_shots_ok = cell.committor.shots_ok;
		}
		if(cell.has_bic) {
			r.has_bic = true;
			r.bic_adequate = cell.bic_adequate;
		}
		if(cell.has_controls) {
			r.has_e9 = true;
			r.e9_known_answer = cell.known_answer;
			r.e9_wrong_rule_detected = cell.wrong_rule_detected;
		}

		// E8
		const SwapAcceptance sw = swap_acceptance(s.log, a.burn);
		const RoundTrips rt = round_trips_coordinate(s.log, cell.lo, cell.hi, a.burn);
		const RoundTrips rl_all = round_trips_label(s.log, 0), rl_post = round_trips_label(s.log, a.burn);
		const SwapRuleCheck rule = swap_rule_check(s.log, harmonic_bias_function(cell.centers, cell.kappas), a.burn);
		r.has_e8 = true;
		r.e8_method = "exchange";
		r.e8_swap_median = sw.median;
		r.e8_swap_min = sw.min;
		r.e8_trips_min = rt.min;
		r.e8_trips_median = rt.median;
		r.e8_rule_known = true;
		r.e8_rule_ok = rule.rule_ok;
		sa.label_trips_all = rl_all.total;
		sa.label_trips_post_burn = rl_post.total;
		sa.label_traversals_all = rl_all.traversals_total;
		sa.label_traversals_post_burn = rl_post.traversals_total;
		sa.wham_converged = a.wham.info.converged;
		sa.p = a.wham.p;
		sa.thinned_counts = a.thinned;
		sa.verdict = evaluate_gates(r, th);
		out.sets.push_back(sa);
	}

	out.all_sets_pass = true;
	double lo = INFINITY, hi = -INFINITY;
	size_t ndef = 0;
	for(size_t i = 0; i < out.sets.size(); i++) {
		out.all_sets_pass = out.all_sets_pass && out.sets[i].verdict.all_pass;
		if(out.sets[i].delta_g_defined) {
			ndef++;
			lo = std::min(lo, out.sets[i].delta_g);
			hi = std::max(hi, out.sets[i].delta_g);
		}
	}
	if(ndef > 0) {
		out.delta_g_spread = hi - lo;
	}
	out.converged = out.all_sets_pass && ndef == out.sets.size() && out.delta_g_spread <= 2.;
	return out;
}

}
