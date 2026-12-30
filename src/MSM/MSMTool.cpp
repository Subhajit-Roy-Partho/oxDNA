/**
 * @file MSMTool.cpp
 *
 * Reads the oxDNA-style input file and dispatches on `mode`. The analysis mode follows the
 * pre-registered pipeline of the hairpin study (examples/hairpin/analyze_hairpin.py): discretise,
 * implied timescales over a lag grid, Chapman-Kolmogorov test at every lag, choose the analysis lag
 * (smallest lag where the slowest timescales are flat and CK passes), then stationary populations of
 * two chosen sets, mean first passage times, bootstrap intervals and a stuck-data report.
 * Results are written as `name value...` lines to <output>.txt (easy to parse and to diff).
 */
#include "MSMTool.h"

#include "Adaptive.h"
#include "Features.h"
#include "KMeans.h"
#include "Markov.h"
#include "Parallel.h"
#include "TPT.h"
#include "Validation.h"
#include "../Utilities/Logger.h"
#include "../Utilities/oxDNAException.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <iostream>
#include <sstream>
#include <thread>

namespace msm {

namespace {

std::string get_string(input_file &in, const char *key, bool mandatory, const std::string &def = "") {
	std::string v = def;
	getInputString(&in, key, v, mandatory ? 1 : 0);
	return v;
}

int get_int(input_file &in, const char *key, int def) {
	int v = def;
	getInputInt(&in, key, &v, 0);
	return v;
}

double get_double(input_file &in, const char *key, double def) {
	double v = def;
	getInputDouble(&in, key, &v, 0);
	return v;
}

template<typename T>
std::vector<T> parse_list(const std::string &s) {
	std::vector<T> out;
	std::string tok;
	std::istringstream ss(s);
	while(std::getline(ss, tok, ',')) {
		if(tok.find_first_not_of(" \t") == std::string::npos) continue;
		std::istringstream ts(tok);
		T v;
		if(!(ts >> v)) throw oxDNAException("cannot parse '%s' in a comma separated list", tok.c_str());
		out.push_back(v);
	}
	return out;
}

std::vector<std::string> read_lines(const std::string &path) {
	std::ifstream in(path);
	if(!in) throw oxDNAException("Cannot open '%s'", path.c_str());
	std::vector<std::string> lines;
	std::string l;
	while(std::getline(in, l)) {
		size_t a = l.find_first_not_of(" \t\r");
		if(a == std::string::npos || l[a] == '#') continue;
		lines.push_back(l.substr(a, l.find_last_not_of(" \t\r") - a + 1));
	}
	return lines;
}

int default_threads() {
	int n = (int) std::thread::hardware_concurrency();
	return n > 0 ? n : 1;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Out {
	std::ofstream file;
	explicit Out(const std::string &path) : file(path) {
		if(!file) throw oxDNAException("Cannot write '%s'", path.c_str());
		file << std::setprecision(12);
	}
	template<typename V>
	void vec(const std::string &name, const V &v) {
		file << name;
		for(auto x : v) file << " " << x;
		file << "\n";
	}
	template<typename T>
	void val(const std::string &name, T v) {
		file << name << " " << v << "\n";
	}
};

// -------------------------------------------------------------------------------- analysis
struct SetsDefinition {
	std::vector<int> a_states, b_states;
	int feature = -1;
	double a_min = 0., b_max = 0.;
};

// quantities of interest for sets A (source) and B (target): dG = -ln(pi_A / pi_B), MFPT A->B and B->A
struct SetQuantities {
	bool valid = false;
	double dG = 0., mfpt_ab = 0., mfpt_ba = 0.;
};

SetQuantities set_quantities(const MSM &m, const std::vector<int> &a, const std::vector<int> &b) {
	SetQuantities q;
	std::vector<int> la, lb;
	for(int s : a) if(m.local_index(s) >= 0) la.push_back(m.local_index(s));
	for(int s : b) if(m.local_index(s) >= 0) lb.push_back(m.local_index(s));
	if(la.empty() || lb.empty()) return q;
	double pa = 0., pb = 0.;
	for(int i : la) pa += m.pi[i];
	for(int i : lb) pb += m.pi[i];
	q.dG = -std::log(pa / pb);
	try {
		q.mfpt_ab = tpt_rates(m.transition_matrix, m.pi, la, lb, m.lag_time()).mfpt_hit;
		q.mfpt_ba = tpt_rates(m.transition_matrix, m.pi, lb, la, m.lag_time()).mfpt_hit;
	}
	catch(oxDNAException &) {
		q.mfpt_ab = q.mfpt_ba = std::nan("");
	}
	q.valid = true;
	return q;
}

int run_analysis(input_file &in) {
	const std::string prefix = get_string(in, "output", false, "msm_out");
	const int threads = get_int(in, "n_threads", default_threads());
	const unsigned long long seed = (unsigned long long) get_int(in, "seed", 1);
	const double dt = get_double(in, "frame_dt", 1.);
	const int n_boot = get_int(in, "n_bootstrap", 100);
	const int ck_boot = get_int(in, "ck_bootstrap", 60);
	std::vector<int> lags = parse_list<int>(get_string(in, "lags", true));
	const int k_its = get_int(in, "n_timescales", 3);
	const int ck_steps = get_int(in, "ck_steps", 4);
	const double ck_z = get_double(in, "ck_z", 3.);
	const double ck_atol = get_double(in, "ck_atol", 0.01);
	const int fixed_lag = get_int(in, "analysis_lag", 0);

	Out out(prefix + ".txt");
	std::vector<DTraj> dtrajs;
	SetsDefinition sets;
	std::unique_ptr<KMeansDiscretizer> disc;
	int n_clusters = 0;

	std::string dtraj_file = get_string(in, "dtraj_file", false);
	if(!dtraj_file.empty()) {
		for(const std::string &l : read_lines(dtraj_file)) {
			std::istringstream ss(l);
			DTraj t;
			int x;
			while(ss >> x) t.push_back(x);
			dtrajs.push_back(t);
		}
	}
	else if(!get_string(in, "feature_matrix_file", false).empty()) {
		// one frame per line: trajectory_index f0 f1 ...; trajectory indices are contiguous (used for benchmarks and tests)
		auto rows = read_columns(get_string(in, "feature_matrix_file", true));
		FeatureSet fs;
		fs.dim = (int) rows.at(0).size() - 1;
		for(const auto &r : rows) {
			size_t ti = (size_t) r[0];
			if(ti >= fs.trajs.size()) fs.trajs.resize(ti + 1);
			fs.trajs[ti].insert(fs.trajs[ti].end(), r.begin() + 1, r.end());
		}
		n_clusters = get_int(in, "n_clusters", 100);
		auto t0 = std::chrono::steady_clock::now();
		disc.reset(new KMeansDiscretizer(n_clusters, seed, threads));
		disc->fit(fs);
		out.val("time.kmeans_fit_s", seconds_since(t0));
		dtrajs = disc->assign(fs);
		out.val("n_frames", fs.n_frames());
		out.val("kmeans_inertia", disc->inertia());
	}
	else {
		FeatureSpec spec;
		spec.obs_file = get_string(in, "obs_file", false, "obs.dat");
		spec.obs_columns = parse_list<int>(get_string(in, "obs_columns", true));
		spec.obs_skip_rows = get_int(in, "obs_skip_rows", 0);
		Frame reference;
		bool has_ref = false;
		if(!get_string(in, "trajectory_file", false).empty()) {
			spec.trajectory_file = get_string(in, "trajectory_file", false);
			spec.n_particles = topology_size(get_string(in, "topology", true));
			reference = read_frame(get_string(in, "rmsd_reference", true), spec.n_particles, 0);
			has_ref = true;
		}
		std::vector<std::string> runs = read_lines(get_string(in, "run_list", true));
		FeatureSet fs;
		fs.dim = spec.dim();
		fs.trajs.resize(runs.size());
		parallel_for((int) runs.size(), threads, [&](int i) { fs.trajs[i] = load_run_features(runs[i], spec, has_ref ? &reference : nullptr); });
		n_clusters = get_int(in, "n_clusters", 100);
		std::string dump = get_string(in, "dump_features", false);
		if(!dump.empty()) {  // for cross-checks against the Python reference
			std::ofstream df(dump);
			df << std::setprecision(12);
			for(size_t i = 0; i < fs.trajs.size(); i++) {
				for(size_t f = 0; f < fs.n_frames((int) i); f++) {
					df << i << " " << f;
					for(int j = 0; j < fs.dim; j++) df << " " << fs.trajs[i][f * fs.dim + j];
					df << "\n";
				}
			}
		}
		disc.reset(new KMeansDiscretizer(n_clusters, seed, threads));
		disc->fit(fs);
		dtrajs = disc->assign(fs);
		out.val("n_runs", runs.size());
		out.val("n_frames", fs.n_frames());
		out.val("kmeans_inertia", disc->inertia());
		sets.feature = get_int(in, "set_feature", -1);
		if(sets.feature >= 0) {
			sets.a_min = get_double(in, "set_a_min", 0.);
			sets.b_max = get_double(in, "set_b_max", 0.);
			std::vector<double> centre(disc->n_states());
			for(int c = 0; c < disc->n_states(); c++) centre[c] = disc->center(c)[sets.feature];
			threshold_sets(centre, sets.a_min, sets.b_max, sets.a_states, sets.b_states);
		}
	}
	if(sets.a_states.empty() && sets.b_states.empty()) {
		sets.a_states = parse_list<int>(get_string(in, "set_a_states", false));
		sets.b_states = parse_list<int>(get_string(in, "set_b_states", false));
	}
	DTrajSet all = as_set(dtrajs);
	const int n_states = number_of_states(all);
	out.val("n_trajectories", dtrajs.size());
	out.val("n_states", n_states);
	out.vec("set_a", sets.a_states);
	out.vec("set_b", sets.b_states);
	const bool have_sets = !sets.a_states.empty() && !sets.b_states.empty();

	// implied timescales
	auto t_its = std::chrono::steady_clock::now();
	ImpliedTimescales its = implied_timescales(all, lags, k_its, n_boot, dt, seed, threads);
	out.val("time.its_s", seconds_since(t_its));
	double t_ck_total = 0.;
	std::vector<int> ok_lags;
	for(size_t a = 0; a < lags.size(); a++) {
		const int L = lags[a];
		std::string p = "lag." + std::to_string(L) + ".";
		out.vec(p + "timescales", its.its[a]);
		out.vec(p + "timescales_se", its.se[a]);
		out.vec(p + "timescales_lo", its.lo[a]);
		out.vec(p + "timescales_hi", its.hi[a]);
		out.vec(p + "eigenvalues", its.eigenvalues[a]);
		out.val(p + "active_fraction", its.active_fraction[a]);
		bool m1 = true;
		for(int i = 0; i < std::min(2, k_its); i++) {
			double dev = 0.;
			bool flat = its_flatness(its, i, L, 0.15, 2., &dev);
			out.val(p + "flat." + std::to_string(i + 1), flat ? 1 : 0);
			m1 = m1 && flat;
		}
		out.val(p + "M1", m1 ? 1 : 0);
		MSM m = MSM::estimate(all, L, dt, n_states);
		bool m2 = false, m2fu = true;
		try {
			auto t_ck = std::chrono::steady_clock::now();
			CKResult ck = chapman_kolmogorov(all, L, metastable_sets(m), ck_steps, ck_boot, dt, seed, ck_z, ck_atol, threads);
			t_ck_total += seconds_since(t_ck);
			m2 = ck.passed;
			out.val(p + "M2_meta", m2 ? 1 : 0);
			for(size_t s = 0; s < ck.diff.size(); s++) {
				out.vec(p + "ck_meta.diff.set" + std::to_string(s), ck.diff[s]);
				out.vec(p + "ck_meta.sd.set" + std::to_string(s), ck.sd[s]);
				out.vec(p + "ck_meta.pred.set" + std::to_string(s), ck.pred[s]);
				out.vec(p + "ck_meta.est.set" + std::to_string(s), ck.est[s]);
			}
			if(have_sets) {
				CKResult c2 = chapman_kolmogorov(all, L, {sets.a_states, sets.b_states}, ck_steps, ck_boot, dt, seed, ck_z, ck_atol, threads);
				m2fu = c2.passed;
				out.val(p + "M2_sets", m2fu ? 1 : 0);
				for(size_t s = 0; s < c2.diff.size(); s++) out.vec(p + "ck_sets.diff.set" + std::to_string(s), c2.diff[s]);
			}
		}
		catch(oxDNAException &e) {
			out.val(p + "M2_error", std::string("\"") + e.what() + "\"");
			m2 = false;
		}
		if(m1 && m2 && m2fu) ok_lags.push_back(L);
	}

	out.val("time.ck_meta_total_s", t_ck_total);

	// analysis lag: fixed or the smallest lag passing M1 and M2 (the pre-registered rule)
	int lag = fixed_lag > 0 ? fixed_lag : (ok_lags.empty() ? 0 : ok_lags.front());
	out.val("analysis_lag_rule_satisfied", ok_lags.empty() ? 0 : 1);
	out.val("analysis_lag", lag);
	if(lag == 0) lag = lags[lags.size() / 2];
	out.val("lag_used_for_numbers", lag);

	MSM m = MSM::estimate(all, lag, dt, n_states);
	out.vec("stationary_distribution", m.pi_full());
	out.vec("timescales", m.timescales(k_its));
	out.val("active_fraction", m.active_fraction());
	out.val("mle_iterations", m.mle_iterations);
	out.vec("state_counts", state_counts(all, n_states));

	if(have_sets) {
		SetQuantities q = set_quantities(m, sets.a_states, sets.b_states);
		if(q.valid) {
			out.val("dG_AB", q.dG);
			out.val("mfpt_AB", q.mfpt_ab);
			out.val("mfpt_BA", q.mfpt_ba);
			std::vector<SetQuantities> reps(n_boot);
			parallel_for(n_boot, threads, [&](int b) {
				DTrajSet sample = resample(all, bootstrap_indices((int) all.size(), seed + 7, b));
				try {
					reps[b] = set_quantities(MSM::estimate(sample, lag, dt, n_states), sets.a_states, sets.b_states);
				}
				catch(oxDNAException &) {
				}
			});
			std::vector<double> g, f, r;
			for(const auto &x : reps) {
				if(!x.valid) continue;
				g.push_back(x.dG);
				f.push_back(x.mfpt_ab);
				r.push_back(x.mfpt_ba);
			}
			out.val("bootstrap_valid", g.size());
			out.vec("dG_AB_ci95", std::vector<double>{percentile(g, 2.5), percentile(g, 97.5)});
			out.vec("mfpt_AB_ci95", std::vector<double>{percentile(f, 2.5), percentile(f, 97.5)});
			out.vec("mfpt_BA_ci95", std::vector<double>{percentile(r, 2.5), percentile(r, 97.5)});
		}
	}
	// ---- comparison with direct long runs (PROTOCOL section 6): project their frames on the same clusters
	std::string direct_list = get_string(in, "direct_run_list", false);
	if(!direct_list.empty() && disc && have_sets) {
		FeatureSpec spec;
		spec.obs_file = get_string(in, "obs_file", false, "obs.dat");
		spec.obs_columns = parse_list<int>(get_string(in, "obs_columns", true));
		spec.obs_skip_rows = get_int(in, "obs_skip_rows", 0);
		Frame reference;
		bool has_ref = false;
		if(!get_string(in, "trajectory_file", false).empty()) {
			spec.trajectory_file = get_string(in, "trajectory_file", false);
			spec.n_particles = topology_size(get_string(in, "topology", true));
			reference = read_frame(get_string(in, "rmsd_reference", true), spec.n_particles, 0);
			has_ref = true;
		}
		// lines: <run directory> <group> <run id>; segments of one run share the id and are concatenated in file order
		std::vector<std::string> seg_dirs, seg_group, seg_id;
		for(const std::string &l : read_lines(direct_list)) {
			std::istringstream ss(l);
			std::string d, g = "all", id;
			ss >> d >> g >> id;
			seg_dirs.push_back(d);
			seg_group.push_back(g);
			seg_id.push_back(id.empty() ? d : id);
		}
		std::vector<std::vector<double>> seg_feat(seg_dirs.size());
		parallel_for((int) seg_dirs.size(), threads, [&](int i) { seg_feat[i] = load_run_features(seg_dirs[i], spec, has_ref ? &reference : nullptr); });
		std::vector<std::string> ids, groups;
		FeatureSet dfs;
		dfs.dim = spec.dim();
		for(size_t i = 0; i < seg_dirs.size(); i++) {
			size_t k = std::find(ids.begin(), ids.end(), seg_id[i]) - ids.begin();
			if(k == ids.size()) {
				ids.push_back(seg_id[i]);
				groups.push_back(seg_group[i]);
				dfs.trajs.emplace_back();
			}
			dfs.trajs[k].insert(dfs.trajs[k].end(), seg_feat[i].begin(), seg_feat[i].end());
		}
		std::vector<DTraj> dl = disc->assign(dfs);
		std::vector<char> in_a(disc->n_states(), 0), in_b(disc->n_states(), 0);
		for(int x : sets.a_states) in_a[x] = 1;
		for(int x : sets.b_states) in_b[x] = 1;
		const int block = get_int(in, "direct_block", 100);
		const int nb_boot = get_int(in, "direct_bootstrap", 200);
		auto population = [&](const std::string &group, const char *tag) {
			std::vector<std::pair<long long, long long>> blocks;
			for(size_t r = 0; r < dl.size(); r++) {
				if(group != "all" && groups[r] != group) continue;
				for(size_t b = 0; b + block <= dl[r].size(); b += block) {
					long long na = 0, nbb = 0;
					for(int f = 0; f < block; f++) {
						na += in_a[dl[r][b + f]];
						nbb += in_b[dl[r][b + f]];
					}
					blocks.push_back({na, nbb});
				}
			}
			if(blocks.empty()) return;
			long long ta = 0, tb = 0;
			for(auto &p : blocks) {
				ta += p.first;
				tb += p.second;
			}
			std::string p = std::string("direct.") + tag + ".";
			out.val(p + "n_blocks", blocks.size());
			out.val(p + "frames_A", ta);
			out.val(p + "frames_B", tb);
			if(ta == 0 || tb == 0) return;
			out.val(p + "dG_AB", -std::log((double) ta / tb));
			std::vector<double> g;
			std::mt19937_64 rng(seed + 99);
			for(int b = 0; b < nb_boot; b++) {
				long long sa = 0, sb = 0;
				for(size_t k = 0; k < blocks.size(); k++) {
					auto &pk = blocks[std::uniform_int_distribution<size_t>(0, blocks.size() - 1)(rng)];
					sa += pk.first;
					sb += pk.second;
				}
				if(sa > 0 && sb > 0) g.push_back(-std::log((double) sa / sb));
			}
			out.vec(p + "dG_AB_ci95", std::vector<double>{percentile(g, 2.5), percentile(g, 97.5)});
			// whole runs resampled: the frame blocks can be shorter than the relaxation time (reported, not a gate)
			std::vector<std::pair<long long, long long>> per_run;
			for(size_t r = 0; r < dl.size(); r++) {
				if(group != "all" && groups[r] != group) continue;
				long long na = 0, nbb = 0;
				for(int x : dl[r]) {
					na += in_a[x];
					nbb += in_b[x];
				}
				per_run.push_back({na, nbb});
			}
			std::vector<double> gr;
			std::mt19937_64 rng_r(seed + 199);
			for(int b = 0; b < 2000; b++) {
				long long sa = 0, sb = 0;
				for(size_t k = 0; k < per_run.size(); k++) {
					auto &pk = per_run[std::uniform_int_distribution<size_t>(0, per_run.size() - 1)(rng_r)];
					sa += pk.first;
					sb += pk.second;
				}
				if(sa > 0 && sb > 0) gr.push_back(-std::log((double) sa / sb));
			}
			out.vec(p + "dG_AB_ci95_runs", std::vector<double>{percentile(gr, 2.5), percentile(gr, 97.5)});
		};
		population("all", "all");
		population("folded", "folded_start");
		population("unfolded", "unfolded_start");
		// hysteresis first-passage times at frame level on feature `set_feature` (A: >= direct_a_min, B: <= direct_b_max)
		if(sets.feature >= 0) {
			double amin = get_double(in, "direct_a_min", sets.a_min), bmax = get_double(in, "direct_b_max", sets.b_max);
			double dstep = get_double(in, "direct_frame_dt", 1.);
			HysteresisTimes h;
			for(size_t r = 0; r < dfs.trajs.size(); r++) {
				std::vector<double> v(dfs.n_frames((int) r));
				for(size_t f = 0; f < v.size(); f++) v[f] = dfs.trajs[r][f * dfs.dim + sets.feature];
				hysteresis_times(v, amin, bmax, dstep, h);
			}
			const std::vector<double> &t_ab = h.a_to_b, &t_ba = h.b_to_a;
			auto mean = [](const std::vector<double> &v) { double s = 0.; for(double x : v) s += x; return v.empty() ? std::nan("") : s / v.size(); };
			out.val("direct.kinetics.n_A_to_B", t_ab.size());
			out.val("direct.kinetics.mean_time_A_to_B", mean(t_ab));
			out.val("direct.kinetics.n_B_to_A", t_ba.size());
			out.val("direct.kinetics.mean_time_B_to_A", mean(t_ba));
			out.val("direct.kinetics.n_runs", dfs.trajs.size());
			out.val("direct.kinetics.residence_time_A", t_ab.empty() ? std::nan("") : h.time_a / t_ab.size());
			out.val("direct.kinetics.residence_time_B", t_ba.empty() ? std::nan("") : h.time_b / t_ba.size());
		}
	}

	StuckReport sr = stuck_report(all, lag, have_sets ? std::vector<std::vector<int>>{sets.a_states, sets.b_states} : std::vector<std::vector<int>>{}, dt,
			get_int(in, "min_crossings", 10));
	out.val("stuck_ok", sr.ok() ? 1 : 0);
	for(const auto &f : sr.flags) out.val("stuck_flag", f.severity + ":" + f.code);
	for(size_t i = 0; i < sr.set_transitions.size(); i++) out.vec("set_transitions.row" + std::to_string(i), sr.set_transitions[i]);
	std::cout << "oxDNA_msm: wrote " << prefix << ".txt (analysis lag " << lag << ", " << dtrajs.size() << " trajectories, " << n_states << " states)\n";
	return 0;
}

// -------------------------------------------------------------------------------- adaptive
int run_adaptive(input_file &in) {
	AdaptiveSettings s;
	s.oxdna_binary = get_string(in, "oxdna_binary", false, "oxDNA");
	s.template_input = get_string(in, "template_input", true);
	s.workdir = get_string(in, "workdir", true);
	s.topology = get_string(in, "topology", true);
	s.extra_files = parse_list<std::string>(get_string(in, "extra_files", false));
	s.extra_files.push_back(s.topology);
	s.strategy = parse_strategy(get_string(in, "strategy", false, "least_counts"));
	s.rounds = get_int(in, "rounds", 1);
	s.runs_per_round = get_int(in, "runs_per_round", 100);
	long long steps = 100000;
	getInputLLInt(&in, "steps_per_run", &steps, 0);
	s.steps = steps;
	s.n_clusters = get_int(in, "n_clusters", 100);
	s.lag = get_int(in, "lag", 8);
	s.frame_dt = get_double(in, "frame_dt", 1.);
	s.seed = (unsigned long long) get_int(in, "seed", 1);
	s.n_threads = get_int(in, "n_threads", default_threads());
	s.trajectory_file = get_string(in, "trajectory_file", false, "trajectory.dat");
	s.features.obs_file = get_string(in, "obs_file", false, "obs.dat");
	s.features.obs_columns = parse_list<int>(get_string(in, "obs_columns", true));
	s.features.obs_skip_rows = get_int(in, "obs_skip_rows", 0);
	s.rmsd_reference = get_string(in, "rmsd_reference", false);
	if(!s.rmsd_reference.empty()) s.features.trajectory_file = s.trajectory_file;
	s.seed_runs = read_lines(get_string(in, "seed_run_list", false, "/dev/null"));
	s.farm.launcher = get_string(in, "launcher", false, "local");
	s.farm.n_slots = get_int(in, "n_workers", 4);
	s.farm.gpus = parse_list<int>(get_string(in, "gpus", false));
	s.farm.runs_per_gpu = get_int(in, "runs_per_gpu", 1);
	s.farm.nice = get_int(in, "nice", 19);
	// substitute_NAME = value  ->  @NAME@
	std::vector<std::string> keys;
	getInputKeys(&in, "substitute_", &keys, 0);
	for(const auto &k : keys) s.substitutions.push_back({k.substr(11), get_string(in, k.c_str(), true)});
	AdaptiveCampaign campaign(s);
	campaign.run();
	return 0;
}

}

int run_tool(input_file &input) {
	std::string mode = get_string(input, "mode", true);
	if(mode == "analyse" || mode == "analyze") return run_analysis(input);
	if(mode == "adaptive") return run_adaptive(input);
	if(mode == "selftest") return run_selftest();
	throw oxDNAException("Unknown mode '%s' (analyse, adaptive, selftest)", mode.c_str());
}

}
