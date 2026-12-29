/**
 * @file    UmbrellaExchangeManager.cpp
 * @brief   Window-exchange umbrella sampling, one MPI rank per window. The algorithm is in Utilities/UmbrellaExchange.h; this file
 *          connects it to the MD backend (restraint built from the symmetric pair of mutual traps, collective variable read from the
 *          particles, new window parameters pushed to the traps) and handles files and restarts.
 */

#include <mpi.h>
#include <sys/stat.h>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <chrono>

#include "UmbrellaExchangeManager.h"
#include "../Backends/SimBackend.h"
#include "../Boxes/BaseBox.h"
#include "../Forces/MutualTrap.h"
#include "../Particles/BaseParticle.h"
#include "../Utilities/ConfigInfo.h"
#include "../Utilities/Utils.h"
#include "../Utilities/oxDNAException.h"

namespace {

/// mkdir -p
void make_dirs(const std::string &path) {
	std::string partial;
	std::stringstream ss(path);
	std::string part;
	if(!path.empty() && path[0] == '/') partial = "/";
	while(std::getline(ss, part, '/')) {
		if(part.empty()) continue;
		partial += part + "/";
		if(mkdir(partial.c_str(), 0775) != 0 && errno != EEXIST) {
			throw oxDNAException("Cannot create the directory '%s'", partial.c_str());
		}
	}
}

std::vector<double> parse_doubles(const std::string &text, const char *what) {
	std::vector<double> out;
	for(const std::string &item : Utils::split(text, ',')) {
		std::string t = item;
		t.erase(std::remove_if(t.begin(), t.end(), ::isspace), t.end());
		if(t.empty()) continue;
		char *end;
		double v = strtod(t.c_str(), &end);
		if(*end != '\0') throw oxDNAException("Cannot read '%s' as a number in %s", t.c_str(), what);
		out.push_back(v);
	}
	return out;
}

bool file_exists(const std::string &path) {
	struct stat st;
	return stat(path.c_str(), &st) == 0;
}

void copy_file(const std::string &from, const std::string &to) {
	FILE *in = fopen(from.c_str(), "rb");
	if(in == nullptr) throw oxDNAException("Cannot open '%s' for reading", from.c_str());
	FILE *out = fopen(to.c_str(), "wb");
	if(out == nullptr) {
		fclose(in);
		throw oxDNAException("Cannot open '%s' for writing", to.c_str());
	}
	char buf[1 << 16];
	size_t n;
	while((n = fread(buf, 1, sizeof(buf), in)) > 0) {
		fwrite(buf, 1, n, out);
	}
	fclose(in);
	fclose(out);
}

std::string read_whole_file(const std::string &path) {
	std::ifstream f(path);
	if(!f.good()) throw oxDNAException("Cannot open '%s'", path.c_str());
	std::stringstream ss;
	ss << f.rdbuf();
	return ss.str();
}

}

UmbrellaExchangeManager::UmbrellaExchangeManager(input_file input) :
				ParallelManager(input) {

}

UmbrellaExchangeManager::~UmbrellaExchangeManager() {

}

void UmbrellaExchangeManager::_parse_monitors() {
	std::vector<std::string> keys;
	getInputKeys(&_input, "umbrex_monitor_", &keys, 0);
	std::sort(keys.begin(), keys.end());
	for(const std::string &key : keys) {
		std::string spec;
		getInputString(&_input, key.c_str(), spec, 1);
		std::stringstream ss(spec);
		Monitor m;
		if(!(ss >> m.name >> m.type)) throw oxDNAException("%s: expected '<name> <type> key=value ...'", key.c_str());
		std::string token;
		while(ss >> token) {
			size_t eq = token.find('=');
			if(eq == std::string::npos) throw oxDNAException("%s: '%s' is not key=value", key.c_str(), token.c_str());
			std::string k = token.substr(0, eq), v = token.substr(eq + 1);
			if(k == "pair" || k == "pairs") {
				for(const std::string &pr : Utils::split(v, ',')) {
					auto ij = Utils::split(pr, ':');
					if(ij.size() != 2) throw oxDNAException("%s: pair '%s' must be written i:j", key.c_str(), pr.c_str());
					m.pairs.emplace_back(atoi(ij[0].c_str()), atoi(ij[1].c_str()));
				}
			}
			else if(k == "cutoff") m.cutoff = atof(v.c_str());
			else if(k == "a1max") m.a1max = atof(v.c_str());
			else if(k == "base_offset") m.base_offset = atof(v.c_str());
			else throw oxDNAException("%s: unknown option '%s'", key.c_str(), k.c_str());
		}
		if(m.type != "distance" && m.type != "mean_distance" && m.type != "pair_count") throw oxDNAException("%s: unknown monitor type '%s'", key.c_str(), m.type.c_str());
		if(m.pairs.empty()) throw oxDNAException("%s: no pairs given", key.c_str());
		_monitors.push_back(m);
	}
}

std::vector<std::string> UmbrellaExchangeManager::_series_header() const {
	std::vector<std::string> names;
	if(_pairs.size() > 1) {
		for(size_t i = 0; i < _pairs.size(); i++) names.push_back(Utils::sformat("d%d", (int) i));
	}
	for(const Monitor &m : _monitors) {
		names.push_back(m.name);
	}
	if(_log_energy) names.push_back("energy");
	return names;
}

std::string UmbrellaExchangeManager::_ckpt_stem(llint block) const {
	return Utils::sformat("%s/ckpt_rank%d_%lld", _outdir.c_str(), _mpi_rank, block);
}

std::vector<llint> UmbrellaExchangeManager::_list_checkpoints() const {
	std::vector<llint> blocks;
	// candidate blocks are multiples of the checkpoint period or the final block: probe a bounded range of names instead of reading the directory
	// (a portable readdir would do as well, but this keeps the code free of dirent)
	for(llint b = 0; b <= _n_blocks; b++) {
		if(b % std::max(_ckpt_every, 1) == 0 || b == _n_blocks) {
			if(b > 0 && file_exists(_ckpt_stem(b) + ".state")) blocks.push_back(b);
		}
	}
	return blocks;
}

llint UmbrellaExchangeManager::_resume_block_agreed_by_all() {
	std::vector<llint> mine = _list_checkpoints();
	int width = std::max(_keep_ckpt, 1);
	std::vector<long long> padded(width, -1);
	for(int i = 0; i < width && i < (int) mine.size(); i++) {
		padded[i] = mine[mine.size() - 1 - i];
	}
	std::vector<long long> all((size_t) width * _mpi_size);
	MPI_Allgather(padded.data(), width, MPI_LONG_LONG, all.data(), width, MPI_LONG_LONG, MPI_COMM_WORLD);
	llint best = 0;
	for(int i = 0; i < width; i++) {
		long long candidate = all[i];
		if(candidate < 0) continue;
		bool everyone = true;
		for(int r = 0; r < _mpi_size && everyone; r++) {
			everyone = std::find(all.begin() + (size_t) r * width, all.begin() + (size_t) (r + 1) * width, candidate) != all.begin() + (size_t) (r + 1) * width;
		}
		if(everyone) best = std::max(best, (llint) candidate);
	}
	return best;
}

void UmbrellaExchangeManager::_read_checkpoint(llint block, std::string &conf_path) {
	std::string text = read_whole_file(_ckpt_stem(block) + ".state");
	std::stringstream ss(text);
	std::string line, sig;
	llint b = -1;
	std::string stats_text;
	_assign.clear();
	while(std::getline(ss, line)) {
		if(line.compare(0, 6, "block ") == 0) b = atoll(line.c_str() + 6);
		else if(line.compare(0, 10, "signature ") == 0) sig = line.substr(10);
		else if(line.compare(0, 7, "assign ") == 0) {
			std::stringstream as(line.substr(7));
			int w;
			while(as >> w) _assign.push_back(w);
		}
		else if(line == "stats") {
			std::string rest((std::istreambuf_iterator<char>(ss)), std::istreambuf_iterator<char>());
			stats_text = rest;
			break;
		}
	}
	std::string expected = _windows.signature() + Utils::sformat("seed=%llu;rule=%s;equil=%lld", (unsigned long long) _exchange_seed, umbrex::rule_to_string(_rule).c_str(), _equil_blocks);
	if(b != block || sig != expected) {
		throw oxDNAException("The checkpoint '%s' was written with different windows, seed, rule or equilibration length: refusing to resume", (_ckpt_stem(block) + ".state").c_str());
	}
	if((int) _assign.size() != _mpi_size) throw oxDNAException("The checkpoint has %d replicas, this run has %d ranks", (int) _assign.size(), _mpi_size);
	_stats = umbrex::ExchangeStats::from_text(stats_text);
	conf_path = _ckpt_stem(block) + ".conf";
}

void UmbrellaExchangeManager::_write_checkpoint() {
	_backend->print_conf(false, true); // writes <prefix>/<lastconf_file> (after copying GPU data back)
	std::string stem = _ckpt_stem(_block);
	copy_file(_prefix + _lastconf_name, stem + ".conf.tmp");
	rename((stem + ".conf.tmp").c_str(), (stem + ".conf").c_str());

	std::string expected = _windows.signature() + Utils::sformat("seed=%llu;rule=%s;equil=%lld", (unsigned long long) _exchange_seed, umbrex::rule_to_string(_rule).c_str(), _equil_blocks);
	std::ostringstream out;
	out << "block " << _block << "\nsignature " << expected << "\nassign";
	for(int w : _assign) out << " " << w;
	out << "\nstats\n" << _stats.to_text();
	std::ofstream f(stem + ".state.tmp");
	f << out.str();
	f.close();
	rename((stem + ".state.tmp").c_str(), (stem + ".state").c_str());

	std::vector<llint> all = _list_checkpoints();
	for(size_t i = 0; i + _keep_ckpt < all.size(); i++) {
		remove((_ckpt_stem(all[i]) + ".state").c_str());
		remove((_ckpt_stem(all[i]) + ".conf").c_str());
	}
}

void UmbrellaExchangeManager::_truncate_text_file(const std::string &path, llint block) const {
	if(!file_exists(path)) return;
	std::ifstream in(path);
	std::vector<std::string> keep;
	std::string line;
	while(std::getline(in, line)) {
		if(!line.empty() && line[0] == '#') keep.push_back(line);
		else if(!line.empty() && atoll(line.c_str()) <= block) keep.push_back(line);
	}
	in.close();
	std::ofstream out(path);
	for(const std::string &l : keep) out << l << "\n";
}

std::string UmbrellaExchangeManager::_window_forces_text(int window) const {
	std::string text = umbrex::symmetric_mutual_traps_text(_pairs, _windows.stiffs[window], _windows.centers[window], _pbc, "umbrex", "umbrex");
	if(!_other_forces_file.empty()) text += "\n" + read_whole_file(_other_forces_file);
	return text;
}

void UmbrellaExchangeManager::load_options() {
	// our own keys first: they decide the files that the backend will read
	std::string centers_text, stiff_text, pair_text, rule_text = "metropolis";
	getInputString(&_input, "umbrex_centers", centers_text, 1);
	getInputString(&_input, "umbrex_stiff", stiff_text, 1);
	std::string pairs_text;
	if(getInputString(&_input, "umbrex_pairs", pairs_text, 0) == KEY_NOT_FOUND) {
		getInputString(&_input, "umbrex_pair", pair_text, 1);
	}
	getInputBool(&_input, "umbrex_pbc", &_pbc, 0);
	getInputBool(&_input, "umbrex_log_energy", &_log_energy, 0);
	getInputLLInt(&_input, "umbrex_block_steps", &_block_steps, 1);
	getInputLLInt(&_input, "umbrex_blocks", &_n_blocks, 1);
	getInputLLInt(&_input, "umbrex_equil_blocks", &_equil_blocks, 0);
	getInputLLInt(&_input, "umbrex_ramp_blocks", &_ramp_blocks, 0);
	int seed = 1;
	getInputInt(&_input, "umbrex_seed", &seed, 0);
	_exchange_seed = (uint64_t) seed;
	getInputString(&_input, "umbrex_rule", rule_text, 0);
	getInputInt(&_input, "umbrex_ckpt_every", &_ckpt_every, 0);
	getInputInt(&_input, "umbrex_keep_ckpt", &_keep_ckpt, 0);
	_outdir = "umbrex_run";
	getInputString(&_input, "umbrex_outdir", _outdir, 0);
	getInputString(&_input, "umbrex_seed_conf", _seed_conf, 0);
	getInputString(&_input, "umbrex_other_forces_file", _other_forces_file, 0);
	_lastconf_name = "last_conf.dat";
	getInputString(&_input, "lastconf_file", _lastconf_name, 0);

	if(!pairs_text.empty()) {
		for(const std::string &item : Utils::split(pairs_text, ',')) {
			auto ij = Utils::split(item, ':');
			if(ij.size() != 2) throw oxDNAException("umbrex_pairs: '%s' must be written i:j", item.c_str());
			_pairs.emplace_back(atoi(ij[0].c_str()), atoi(ij[1].c_str()));
		}
	}
	else {
		std::vector<double> pr = parse_doubles(pair_text, "umbrex_pair");
		if(pr.size() != 2) throw oxDNAException("umbrex_pair needs two particle indices");
		_pairs.emplace_back((int) pr[0], (int) pr[1]);
	}
	_rule = umbrex::rule_from_string(rule_text);
	if(_block_steps <= 0 || _n_blocks <= 0) throw oxDNAException("umbrex_block_steps and umbrex_blocks must be positive");
	if(_ramp_blocks < 0 || _ramp_blocks > _equil_blocks) throw oxDNAException("umbrex_ramp_blocks must be between 0 and umbrex_equil_blocks");
	if(_equil_blocks < 0 || _equil_blocks > _n_blocks) throw oxDNAException("umbrex_equil_blocks must be between 0 and umbrex_blocks");

	// the temperature gives beta; the T of the input is "300K"-style or in simulation units
	number T = 0.;
	std::string T_text;
	getInputString(&_input, "T", T_text, 1);
	T = Utils::get_temperature(T_text);
	_windows = umbrex::Windows(parse_doubles(centers_text, "umbrex_centers"), parse_doubles(stiff_text, "umbrex_stiff"), 1.0 / T);
	if(_windows.size() != _mpi_size) throw oxDNAException("umbrex_centers has %d windows but %d MPI ranks were started (one rank per window)", _windows.size(), _mpi_size);
	_parse_monitors();

	// directories and per-rank output prefix (trajectory, energy, last configuration of rank r go to <outdir>/rank_<r>/)
	make_dirs(_outdir);
	_prefix = Utils::sformat("%s/rank_%d/", _outdir.c_str(), _mpi_rank);
	make_dirs(_prefix);
	MPI_Barrier(MPI_COMM_WORLD);
	_input.add_input_source("output_prefix = " + _prefix);
	if(_input.keys.count("steps") == 0) _input.add_input_source(Utils::sformat("steps = %lld", _n_blocks * _block_steps));

	// restart?
	_assign.resize(_mpi_size);
	for(int r = 0; r < _mpi_size; r++) _assign[r] = r;
	_stats = umbrex::ExchangeStats(_windows.size(), _mpi_size);
	std::string conf_path;
	_block = _resume_block_agreed_by_all();
	if(_block > 0) {
		_read_checkpoint(_block, conf_path);
		OX_LOG(Logger::LOG_INFO, "Umbrella exchange: resuming from block %lld", _block);
		_input.add_input_source("conf_file = " + conf_path);
		_input.add_input_source("refresh_vel = 0");
	}
	else if(!_seed_conf.empty()) {
		std::string conf = Utils::sformat(_seed_conf.c_str(), _mpi_rank);
		_input.add_input_source("conf_file = " + conf);
	}

	// the restraint of the window this rank starts in
	std::string forces_path = _prefix + "umbrex_forces.dat";
	std::ofstream f(forces_path);
	f << _window_forces_text(_assign[_mpi_rank]);
	f.close();
	_input.add_input_source("external_forces = 1\nexternal_forces_file = " + forces_path);

	SimManager::load_options();
}

void UmbrellaExchangeManager::init() {
	// a different seed for every rank and, after a restart, a different stream from the one that produced the checkpoint
	_seed = _seed + _mpi_rank + 104729 * (int) (_block / std::max(_ckpt_every, 1));
	SimManager::init();

	for(auto &force : CONFIG_INFO->forces) {
		if(force->get_group_name() == "umbrex") {
			MutualTrap *trap = dynamic_cast<MutualTrap *>(force.get());
			if(trap != nullptr) _traps.push_back(trap);
		}
	}
	if(_traps.size() != 2 * _pairs.size()) throw oxDNAException("Umbrella exchange: expected the %d mutual traps of the restraint, found %d", (int) (2 * _pairs.size()), (int) _traps.size());
	for(auto &pr : _pairs) {
		if(pr.first >= CONFIG_INFO->N() || pr.second >= CONFIG_INFO->N()) throw oxDNAException("restrained pair %d, %d is outside the %d particles", pr.first, pr.second, CONFIG_INFO->N());
	}

	// a restart truncates the series to the checkpoint; a fresh start empties files of an earlier run
	std::string series_path = Utils::sformat("%s/series_rank%d.dat", _outdir.c_str(), _mpi_rank);
	_truncate_text_file(series_path, _block);
	if(_mpi_rank == 0) {
		_truncate_text_file(_outdir + "/assign.dat", _block);
		_truncate_text_file(_outdir + "/swaps.dat", _block);
	}
}

void UmbrellaExchangeManager::_set_window(int window) {
	for(MutualTrap *trap : _traps) {
		trap->_r0 = _windows.centers[window];
		trap->_stiff = _windows.stiffs[window];
		trap->_rate = 0.;
		trap->_stiff_rate = 0.;
	}
}

double UmbrellaExchangeManager::_distance(int i, int j) const {
	auto &parts = CONFIG_INFO->particles();
	if(_pbc) return CONFIG_INFO->box->min_image(parts[i]->pos, parts[j]->pos).module();
	return (CONFIG_INFO->box->get_abs_pos(parts[j]) - CONFIG_INFO->box->get_abs_pos(parts[i])).module();
}

std::vector<double> UmbrellaExchangeManager::_pair_distances() const {
	std::vector<double> d;
	for(auto &pr : _pairs) d.push_back(_distance(pr.first, pr.second));
	return d;
}

std::vector<double> UmbrellaExchangeManager::_measure(double &cv, std::vector<double> &d) const {
	d = _pair_distances();
	cv = 0.;
	for(double x : d) cv += x;
	cv /= d.size();
	std::vector<double> extra;
	auto &parts = CONFIG_INFO->particles();
	for(const Monitor &m : _monitors) {
		double value = 0.;
		if(m.type == "distance") {
			value = _distance(m.pairs[0].first, m.pairs[0].second);
		}
		else if(m.type == "mean_distance") {
			for(auto &pr : m.pairs) value += _distance(pr.first, pr.second);
			value /= m.pairs.size();
		}
		else { // pair_count: base-site distance below the cutoff and a1 vectors pointing against each other
			for(auto &pr : m.pairs) {
				BaseParticle *a = parts[pr.first], *b = parts[pr.second];
				// a1 is the first row of orientationT (the interactions use p->orientationT.v1), not of orientation
				LR_vector site_a = a->pos + a->orientationT.v1 * m.base_offset;
				LR_vector site_b = b->pos + b->orientationT.v1 * m.base_offset;
				double d = CONFIG_INFO->box->min_image(site_a, site_b).module();
				if(d < m.cutoff && (a->orientationT.v1 * b->orientationT.v1) < m.a1max) value += 1.;
			}
		}
		extra.push_back(value);
	}
	if(_log_energy) extra.push_back(CONFIG_INFO->interaction->get_system_energy(CONFIG_INFO->particles(), CONFIG_INFO->lists));
	return extra;
}

void UmbrellaExchangeManager::_run_block_steps(llint n) {
	// the same loop body as SimManager::run(), without the stop flag: a block always finishes so that all ranks stay in step
	for(llint i = 0; i < n; i++, _steps_run++) {
		if(_backend->current_step() == _time_scale_manager.next_step) {
			if(_steps_run > 0) _backend->print_conf();
			setTSNextStep(&_time_scale_manager);
		}
		try {
			if(_steps_run > 0 && _steps_run % _fix_diffusion_every == 0) _backend->fix_diffusion();
			_backend->update_observables_data();
			_backend->print_observables();
			_backend->sim_step();
			_backend->increment_current_step();
		}
		catch(oxDNAException &e) {
			std::string filename = _backend->print_error_conf();
			throw oxDNAException("%s ----> the last configuration has been printed to %s", e.what(), filename.c_str());
		}
	}
}

void UmbrellaExchangeManager::run() {
	std::string series_path = Utils::sformat("%s/series_rank%d.dat", _outdir.c_str(), _mpi_rank);
	bool fresh_series = !file_exists(series_path) || _block == 0;
	_series.open(series_path, fresh_series ? std::ios::trunc : std::ios::app);
	if(fresh_series) {
		_series << "# block window phase cv";
		for(const std::string &n : _series_header()) _series << " " << n;
		_series << "\n";
	}
	if(_mpi_rank == 0) {
		bool fresh = _block == 0;
		_assign_file.open(_outdir + "/assign.dat", fresh ? std::ios::trunc : std::ios::app);
		_swaps_file.open(_outdir + "/swaps.dat", fresh ? std::ios::trunc : std::ios::app);
		if(fresh) {
			_assign_file << "# block assign[replica]=window\n";
			_swaps_file << "# block window_a window_b replica_a replica_b delta p_accept accepted\n";
		}
	}

	_set_window(_assign[_mpi_rank]);
	// optional ramp (fresh runs only): the restraint centre starts at the distance of the seed configuration and reaches the window centre after _ramp_blocks blocks
	std::vector<double> d0 = _pair_distances();
	double ramp_from = 0.;
	for(double x : d0) ramp_from += x / d0.size();
	bool ramping = _ramp_blocks > 0 && _block == 0;
	const double ramp_to = _windows.centers[_assign[_mpi_rank]];
	if(ramping) {
		for(MutualTrap *trap : _traps) trap->_r0 = ramp_from;
	}
	_backend->apply_changes_to_simulation_data();
	SimManager::started = true;

	// where the time goes (seconds, per rank): MD steps, GPU->host copy, measurement, waiting for the other ranks plus exchange, host->GPU copy of the new window, checkpoints
	using clock = std::chrono::steady_clock;
	auto seconds = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
	double t_md = 0., t_copy_back = 0., t_measure = 0., t_comm = 0., t_apply = 0., t_ckpt = 0.;
	auto t_start = clock::now();
	long long n_swapped_here = 0;

	while(_block < _n_blocks) {
		_block++;
		if(ramping) {
			double x = std::min(1.0, (double) (_block - 1) / (double) _ramp_blocks);
			for(MutualTrap *trap : _traps) trap->_r0 = ramp_from + (ramp_to - ramp_from) * x;
			_backend->apply_changes_to_simulation_data();
			if(_block > _ramp_blocks) ramping = false;
		}
		auto t0 = clock::now();
		_run_block_steps(_block_steps);
		auto t1 = clock::now();
		_backend->apply_simulation_data_changes(); // GPU -> host copy; nothing to do on CPU
		auto t2 = clock::now();

		double cv;
		std::vector<double> dvec;
		std::vector<double> extra = _measure(cv, dvec);
		if(_pairs.size() > 1) extra.insert(extra.begin(), dvec.begin(), dvec.end());
		auto t3 = clock::now();
		int phase = _block <= _equil_blocks ? 0 : 1;
		int window_now = _assign[_mpi_rank];
		_series << _block << " " << window_now << " " << phase << " " << Utils::sformat("%.10g", cv);
		for(double e : extra) _series << " " << Utils::sformat("%.10g", e);
		_series << "\n";
		_series.flush();

		int m = (int) _pairs.size();
		std::vector<double> flat((size_t) m * _mpi_size);
		MPI_Allgather(dvec.data(), m, MPI_DOUBLE, flat.data(), m, MPI_DOUBLE, MPI_COMM_WORLD);
		std::vector<std::vector<double>> cvs(_mpi_size);
		for(int r = 0; r < _mpi_size; r++) cvs[r].assign(flat.begin() + (size_t) r * m, flat.begin() + (size_t) (r + 1) * m);
		std::vector<umbrex::SwapRecord> swaps;
		_assign = umbrex::exchange_step(_windows, _assign, cvs, _block, _exchange_seed, _rule, &_stats, phase == 1, &swaps);
		auto t4 = clock::now();
		int window_new = _assign[_mpi_rank];
		if(window_new != window_now) {
			_set_window(window_new);
			_backend->apply_changes_to_simulation_data(); // CUDA: new trap parameters are copied to the device here
			n_swapped_here++;
		}
		auto t5 = clock::now();
		t_md += seconds(t0, t1);
		t_copy_back += seconds(t1, t2);
		t_measure += seconds(t2, t3) ;
		t_comm += seconds(t3, t4);
		t_apply += seconds(t4, t5);

		if(_mpi_rank == 0) {
			_assign_file << _block;
			for(int w : _assign) _assign_file << " " << w;
			_assign_file << "\n";
			for(const auto &s : swaps) {
				_swaps_file << Utils::sformat("%lld %d %d %d %d %.8g %.8g %d\n", _block, s.window_a, s.window_b, s.replica_a, s.replica_b, s.delta, s.p_accept, s.accepted ? 1 : 0);
			}
			_assign_file.flush();
			_swaps_file.flush();
		}

		int stop_local = SimManager::stop ? 1 : 0, stop_any = 0;
		MPI_Allreduce(&stop_local, &stop_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
		bool last = _block == _n_blocks || stop_any;
		auto t6 = clock::now();
		if(_ckpt_every > 0 && (_block % _ckpt_every == 0 || last)) _write_checkpoint();
		t_ckpt += seconds(t6, clock::now());
		if(stop_any) {
			OX_LOG(Logger::LOG_INFO, "Umbrella exchange: stop requested, checkpoint written at block %lld", _block);
			break;
		}
	}

	{
		FILE *tf = fopen(Utils::sformat("%s/timing_rank%d.txt", _outdir.c_str(), _mpi_rank).c_str(), "w");
		if(tf != nullptr) {
			fprintf(tf, "blocks_run %lld block_steps %lld total_s %.4f md_s %.4f copy_back_s %.4f measure_s %.4f exchange_wait_s %.4f apply_s %.4f ckpt_s %.4f window_changes %lld\n", _block, _block_steps, seconds(t_start, clock::now()), t_md, t_copy_back, t_measure, t_comm, t_apply, t_ckpt, n_swapped_here);
			fclose(tf);
		}
	}

	if(_mpi_rank == 0) {
		FILE *f = fopen((_outdir + "/stats.json").c_str(), "w");
		if(f != nullptr) {
			fprintf(f, "{\"block\": %lld, \"seed\": %llu, \"rule\": \"%s\", \"equil_blocks\": %lld,\n \"windows\": {\"beta\": %.12g, \"centers\": [", _block, (unsigned long long) _exchange_seed, umbrex::rule_to_string(_rule).c_str(), _equil_blocks, _windows.beta);
			for(int w = 0; w < _windows.size(); w++) fprintf(f, "%s%.12g", w ? ", " : "", _windows.centers[w]);
			fprintf(f, "], \"stiffs\": [");
			for(int w = 0; w < _windows.size(); w++) fprintf(f, "%s%.12g", w ? ", " : "", _windows.stiffs[w]);
			fprintf(f, "]},\n \"acceptance\": [");
			for(int p = 0; p < _windows.size() - 1; p++) fprintf(f, "%s%.6g", p ? ", " : "", _stats.attempts[p] ? _stats.acceptance(p) : -1.);
			fprintf(f, "],\n \"swap_identity\": [");
			for(int p = 0; p < _windows.size() - 1; p++) fprintf(f, "%s%.6g", p ? ", " : "", _stats.attempts[p] ? _stats.swap_identity(p) : -1.);
			fprintf(f, "],\n \"stats\": {\"round_trips\": [");
			for(int r = 0; r < _mpi_size; r++) fprintf(f, "%s%lld", r ? ", " : "", _stats.end_to_end[r] / 2);
			fprintf(f, "]}}\n");
			fclose(f);
		}
	}
	_series.close();
	_backend->apply_simulation_data_changes();
}
