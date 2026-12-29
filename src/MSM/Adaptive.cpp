/**
 * @file Adaptive.cpp
 *
 * One round (AdaptiveCampaign::step):
 *   1. fit k-means on all frames collected so far (a fresh discretisation each round)
 *   2. count frames per state, choose the start state of every new run with the strategy
 *   3. pick a random frame of that state, write it as start.conf (zero velocities) together with
 *      the input file made from the template
 *   4. launch the runs through the farm
 *   5. read their features and append them to the data set; record the run in runs.list
 * runs.list (one line per run: dir round seed start_state start_ref) is the only state; a campaign
 * resumes by reading it again, so it can be killed and restarted at any time between runs.
 */
#include "Adaptive.h"

#include "Parallel.h"
#include "../Utilities/Logger.h"
#include "../Utilities/oxDNAException.h"

#include <sys/stat.h>
#include <atomic>
#include <cerrno>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace msm {

Strategy parse_strategy(const std::string &name) {
	if(name == "least_counts") return Strategy::LEAST_COUNTS;
	if(name == "inverse_counts") return Strategy::INVERSE_COUNTS;
	if(name == "uniform_states") return Strategy::UNIFORM_STATES;
	if(name == "population") return Strategy::POPULATION;
	if(name == "initial") return Strategy::INITIAL;
	throw oxDNAException("Unknown strategy '%s' (least_counts, inverse_counts, uniform_states, population, initial)", name.c_str());
}

std::vector<int> select_starts(Strategy strategy, const std::vector<long long> &counts, int n, std::mt19937_64 &rng) {
	std::vector<int> avail;
	for(size_t i = 0; i < counts.size(); i++) {
		if(counts[i] > 0) avail.push_back((int) i);
	}
	if(avail.empty()) {
		throw oxDNAException("select_starts: no populated state to start from");
	}
	std::vector<int> out;
	if(strategy == Strategy::LEAST_COUNTS) {
		std::vector<double> virt;
		for(int s : avail) virt.push_back((double) counts[s]);
		for(int k = 0; k < n; k++) {
			double m = *std::min_element(virt.begin(), virt.end());
			std::vector<int> ties;
			for(size_t j = 0; j < virt.size(); j++) {
				if(virt[j] == m) ties.push_back((int) j);
			}
			int j = ties[std::uniform_int_distribution<size_t>(0, ties.size() - 1)(rng)];
			out.push_back(avail[j]);
			virt[j] += 1.;
		}
	}
	else if(strategy == Strategy::INVERSE_COUNTS || strategy == Strategy::POPULATION) {
		std::vector<double> w;
		for(int s : avail) w.push_back(strategy == Strategy::INVERSE_COUNTS ? 1. / counts[s] : (double) counts[s]);
		std::discrete_distribution<int> pick(w.begin(), w.end());
		for(int k = 0; k < n; k++) out.push_back(avail[pick(rng)]);
	}
	else if(strategy == Strategy::UNIFORM_STATES) {
		for(int k = 0; k < n; k++) out.push_back(avail[std::uniform_int_distribution<size_t>(0, avail.size() - 1)(rng)]);
	}
	else {
		throw oxDNAException("select_starts: the 'initial' strategy is handled by the campaign");
	}
	return out;
}

// ------------------------------------------------------------------ small POSIX helpers (C++14: no <filesystem>)
namespace {

bool file_exists(const std::string &p) {
	struct stat st;
	return stat(p.c_str(), &st) == 0;
}

void make_dirs(const std::string &path) {
	std::string cur;
	std::istringstream ss(path);
	std::string part;
	if(!path.empty() && path[0] == '/') cur = "/";
	while(std::getline(ss, part, '/')) {
		if(part.empty()) continue;
		cur += part + "/";
		if(mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
			throw oxDNAException("Cannot create directory '%s'", cur.c_str());
		}
	}
}

void copy_file(const std::string &from, const std::string &to) {
	std::ifstream in(from, std::ios::binary);
	std::ofstream out(to, std::ios::binary);
	if(!in || !out) {
		throw oxDNAException("Cannot copy '%s' to '%s'", from.c_str(), to.c_str());
	}
	out << in.rdbuf();
}

std::string read_text(const std::string &path) {
	std::ifstream in(path);
	if(!in) throw oxDNAException("Cannot open '%s'", path.c_str());
	std::stringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

std::string base_name(const std::string &p) {
	size_t k = p.find_last_of('/');
	return k == std::string::npos ? p : p.substr(k + 1);
}

void replace_all(std::string &text, const std::string &from, const std::string &to) {
	size_t pos = 0;
	while((pos = text.find(from, pos)) != std::string::npos) {
		text.replace(pos, from.size(), to);
		pos += to.size();
	}
}

}

// ------------------------------------------------------------------ process farm
void run_jobs(const std::vector<Job> &jobs, const FarmSettings &farm, const std::string &batch_dir) {
	if(jobs.empty()) return;
	if(farm.launcher == "commands") {
		std::ofstream out(batch_dir + "/jobs.txt");
		for(const auto &j : jobs) {
			out << "cd " << j.dir << " && " << j.command << " > stdout.txt 2>&1 && touch done\n";
		}
		out.close();
		OX_LOG(Logger::LOG_INFO, "wrote %d jobs to %s/jobs.txt; waiting for the done markers", (int) jobs.size(), batch_dir.c_str());
		while(true) {
			size_t finished = 0;
			for(const auto &j : jobs) {
				if(file_exists(j.dir + "/done")) finished++;
			}
			if(finished == jobs.size()) return;
			sleep(farm.poll_seconds);
		}
	}
	if(farm.launcher != "local") {
		throw oxDNAException("Unknown launcher '%s' (local, commands)", farm.launcher.c_str());
	}

	const int n_slots = farm.gpus.empty() ? farm.n_slots : (int) farm.gpus.size() * farm.runs_per_gpu;
	std::atomic<int> next(0);
	std::atomic<bool> failed(false);
	std::mutex err_mutex;
	std::string err;
	auto worker = [&](int slot) {
		for(int i = next.fetch_add(1); i < (int) jobs.size() && !failed; i = next.fetch_add(1)) {
			std::string cmd = "cd '" + jobs[i].dir + "' && ";
			if(!farm.gpus.empty()) {
				cmd += "CUDA_VISIBLE_DEVICES=" + std::to_string(farm.gpus[slot / farm.runs_per_gpu]) + " ";
			}
			if(farm.nice > 0) {
				cmd += "nice -n " + std::to_string(farm.nice) + " ";
			}
			cmd += jobs[i].command + " > stdout.txt 2>&1";
			int rc = std::system(cmd.c_str());
			if(rc != 0) {
				std::lock_guard<std::mutex> lock(err_mutex);
				err = "run in " + jobs[i].dir + " failed (status " + std::to_string(rc) + ")";
				failed = true;
			}
			else {
				std::ofstream done(jobs[i].dir + "/done");
			}
		}
	};
	std::vector<std::thread> pool;
	for(int s = 0; s < n_slots; s++) pool.emplace_back(worker, s);
	for(auto &t : pool) t.join();
	if(failed) {
		throw oxDNAException("%s", err.c_str());
	}
}

// ------------------------------------------------------------------ campaign
AdaptiveCampaign::AdaptiveCampaign(const AdaptiveSettings &s) : _s(s), _rng(s.seed), _next_seed(1 + (s.seed * 1000003ULL) % 1000000000ULL) {  // run seeds must fit in the 32-bit `seed` key of oxDNA

	_n_particles = topology_size(_s.topology);
	_s.features.n_particles = _n_particles;
	if(!_s.features.trajectory_file.empty() && !_s.rmsd_reference.empty()) {
		_reference = read_frame(_s.rmsd_reference, _n_particles, 0);
		_has_reference = true;
	}
	_features.dim = _s.features.dim();
	for(const char *key : {"@SEED@", "@CONF@", "@STEPS@"}) {
		if(read_text(_s.template_input).find(key) == std::string::npos) {
			throw oxDNAException("template input '%s' lacks the placeholder %s", _s.template_input.c_str(), key);
		}
	}
	make_dirs(_s.workdir);
}

void AdaptiveCampaign::add_run(const RunInfo &info) {
	std::vector<double> f = load_run_features(info.dir, _s.features, _has_reference ? &_reference : nullptr);
	_features.trajs.push_back(std::move(f));
	_runs.push_back(info);
}

void AdaptiveCampaign::append_runs_list(const RunInfo &info) const {
	std::ofstream out(_s.workdir + "/runs.list", std::ios::app);
	out << info.dir << " " << info.round << " " << info.seed << " " << info.start_state << " " << (info.start_ref.empty() ? "-" : info.start_ref) << "\n";
}

void AdaptiveCampaign::load_state() {
	std::string list = _s.workdir + "/runs.list";
	if(!file_exists(list)) {
		for(const auto &d : _s.seed_runs) {
			RunInfo info{d, -1, 0, -1, ""};
			add_run(info);
			append_runs_list(info);
		}
		OX_LOG(Logger::LOG_INFO, "seeded with %d runs, %d frames", (int) _runs.size(), (int) _features.n_frames());
		return;
	}
	std::ifstream in(list);
	std::string line;
	while(std::getline(in, line)) {
		std::istringstream ss(line);
		RunInfo info;
		std::string ref;
		if(!(ss >> info.dir >> info.round >> info.seed >> info.start_state >> ref)) {
			throw oxDNAException("%s: malformed line '%s'", list.c_str(), line.c_str());
		}
		info.start_ref = ref == "-" ? "" : ref;
		add_run(info);
		_round = std::max(_round, info.round + 1);
		_next_seed = std::max(_next_seed, info.seed + 1);
	}
	OX_LOG(Logger::LOG_INFO, "resumed: %d runs, %d frames, next round %d", (int) _runs.size(), (int) _features.n_frames(), _round);
}

void AdaptiveCampaign::step() {
	const std::string round_dir = _s.workdir + "/r" + std::string(4 - std::min<size_t>(4, std::to_string(_round).size()), '0') + std::to_string(_round);
	make_dirs(round_dir);

	// 1-2: discretisation and start states
	KMeansDiscretizer disc(_s.n_clusters, _rng(), _s.n_threads);
	disc.fit(_features);
	std::vector<DTraj> dtrajs = disc.assign(_features);
	std::vector<long long> counts = state_counts(as_set(dtrajs), disc.n_states());

	struct Start {
		int state;
		std::string ref;
		int run, frame;
	};
	std::vector<Start> starts;
	if(_s.strategy == Strategy::INITIAL) {
		// the seed runs' first frames, cycled: the baseline without adaptivity
		std::vector<int> seeds;
		for(size_t i = 0; i < _runs.size(); i++) {
			if(_runs[i].round < 0) seeds.push_back((int) i);
		}
		if(seeds.empty()) throw oxDNAException("strategy 'initial' needs seed runs");
		for(int k = 0; k < _s.runs_per_round; k++) {
			int r = seeds[((size_t) _round * _s.runs_per_round + k) % seeds.size()];
			starts.push_back({dtrajs[r][0], "", r, 0});
		}
	}
	else {
		std::vector<int> states = select_starts(_s.strategy, counts, _s.runs_per_round, _rng);
		// frames of every chosen state
		std::vector<std::vector<std::pair<int, int>>> pool(disc.n_states());
		std::vector<char> wanted(disc.n_states(), 0);
		for(int s : states) wanted[s] = 1;
		for(size_t r = 0; r < dtrajs.size(); r++) {
			for(size_t f = 0; f < dtrajs[r].size(); f++) {
				if(wanted[dtrajs[r][f]]) pool[dtrajs[r][f]].push_back({(int) r, (int) f});
			}
		}
		for(int s : states) {
			auto pick = pool[s][std::uniform_int_distribution<size_t>(0, pool[s].size() - 1)(_rng)];
			starts.push_back({s, "", pick.first, pick.second});
		}
	}

	// 3-4: run directories, inputs, farm
	const std::string tpl = read_text(_s.template_input);
	std::vector<Job> jobs;
	std::vector<RunInfo> infos;
	for(size_t k = 0; k < starts.size(); k++) {
		unsigned long long seed = _next_seed++;
		char name[64];
		snprintf(name, sizeof(name), "/run%05d_%llu", (int) k, seed);
		std::string dir = round_dir + name;
		make_dirs(dir);
		for(const auto &f : _s.extra_files) copy_file(f, dir + "/" + base_name(f));
		const RunInfo &src = _runs[starts[k].run];
		Frame frame = read_frame(src.dir + "/" + _s.trajectory_file, _n_particles, starts[k].frame);
		write_conf(dir + "/start.conf", frame);
		std::string text = tpl;
		replace_all(text, "@SEED@", std::to_string(seed));
		replace_all(text, "@CONF@", "start.conf");
		replace_all(text, "@STEPS@", std::to_string(_s.steps));
		for(const auto &kv : _s.substitutions) replace_all(text, "@" + kv.first + "@", kv.second);
		// every @NAME@ must have been substituted
		for(size_t at = text.find('@'); at != std::string::npos; at = text.find('@', at + 1)) {
			size_t end = text.find('@', at + 1);
			if(end == std::string::npos) break;
			std::string name = text.substr(at + 1, end - at - 1);
			bool word = !name.empty() && name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos;
			if(word) throw oxDNAException("unreplaced placeholder @%s@ in the input template", name.c_str());
		}
		std::ofstream(dir + "/input") << text;
		jobs.push_back({dir, _s.oxdna_binary + " input"});
		infos.push_back({dir, _round, seed, starts[k].state, src.dir + ":" + std::to_string(starts[k].frame)});
	}
	OX_LOG(Logger::LOG_INFO, "round %d: launching %d runs of %lld steps (%s)", _round, (int) jobs.size(), _s.steps, _s.farm.launcher.c_str());
	run_jobs(jobs, _s.farm, round_dir);

	// 5: features
	std::vector<std::vector<double>> loaded(infos.size());
	parallel_for((int) infos.size(), _s.n_threads, [&](int i) { loaded[i] = load_run_features(infos[i].dir, _s.features, _has_reference ? &_reference : nullptr); });
	for(size_t i = 0; i < infos.size(); i++) {
		_features.trajs.push_back(std::move(loaded[i]));
		_runs.push_back(infos[i]);
		append_runs_list(infos[i]);
	}
	OX_LOG(Logger::LOG_INFO, "round %d done: %d runs, %d frames, %d states (min/max frames per state %lld/%lld)", _round, (int) _runs.size(), (int) _features.n_frames(), disc.n_states(),
			*std::min_element(counts.begin(), counts.end()), *std::max_element(counts.begin(), counts.end()));
	_round++;
}

void AdaptiveCampaign::run() {
	load_state();
	if(_features.trajs.empty()) {
		throw oxDNAException("adaptive: no seed runs (seed_runs) and no runs.list in %s", _s.workdir.c_str());
	}
	while(_round < _s.rounds) {
		step();
	}
}

}
