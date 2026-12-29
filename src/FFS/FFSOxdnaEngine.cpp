/**
 * @file    FFSOxdnaEngine.cpp
 */
#include "FFSOxdnaEngine.h"

#include "../Backends/MD_CPUBackend.h"
#include "../Backends/Thermostats/BaseThermostat.h"
#include "../Interactions/DNA2Interaction.h"
#include "../Interactions/DNAInteraction.h"
#include "../Interactions/RNAInteraction2.h"
#include "../Managers/SimManager.h"
#include "../Boxes/BaseBox.h"
#include "../Lists/BaseList.h"
#include "../Particles/BaseParticle.h"
#include "../Utilities/ConfigInfo.h"
#include "../Utilities/Logger.h"
#include "../Utilities/Utils.h"
#include "../Utilities/oxDNAException.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>

namespace oxffs {

// ---------------------------------------------------------------------------------------------------------------------
// TrialBackend
// ---------------------------------------------------------------------------------------------------------------------
void TrialBackend::init() {
	FFS_MD_CPUBackend::init();

	const LR_vector &sides = _box->box_sides();
	_box_x = sides.x;
	_box_y = sides.y;
	_box_z = sides.z;
	// same default and key as SimManager
	getInputInt(_config_info->sim_input, "fix_diffusion_every", &_fix_diffusion_every, 0);
	_setup_fast_terms();
}

// The three functions below are FFS_MD_CPUBackend::sim_step(), _ffs_compute_forces() and
// pair_interaction_nonbonded_DNA_with_op() with the term lookups and dynamic_casts done once. The terms are added in the same
// order, so energies, forces and order parameters are bit-identical to those of the backend (tests compare them with the oxDNA
// binary; `ffs_fast_step = false` selects the original sim_step()).
void TrialBackend::_setup_fast_terms() {
	bool dna2 = dynamic_cast<DNA2Interaction *>(_interaction.get()) != nullptr;
	bool rna2 = dynamic_cast<RNA2Interaction *>(_interaction.get()) != nullptr;
	_f_hb = &_interaction->get_interaction_function(DNAInteraction::HYDROGEN_BONDING);
	_f_ev = &_interaction->get_interaction_function(DNAInteraction::NONBONDED_EXCLUDED_VOLUME);
	_f_cross = &_interaction->get_interaction_function(DNAInteraction::CROSS_STACKING);
	_f_coax = &_interaction->get_interaction_function(dna2 ? DNA2Interaction::COAXIAL_STACKING : DNAInteraction::COAXIAL_STACKING);
	_f_dh = nullptr;
	if(dna2) _f_dh = &_interaction->get_interaction_function(DNA2Interaction::DEBYE_HUCKEL);
	else if(rna2) _f_dh = &_interaction->get_interaction_function(RNA2Interaction::DEBYE_HUCKEL);
}

number TrialBackend::_fast_pair(BaseParticle *p, BaseParticle *q) {
	LR_vector computed_r = _box->min_image(p->pos, q->pos);
	if(computed_r.norm() >= _sqr_rcut) {
		return (number) 0.f;
	}
	_interaction->set_computed_r(computed_r);
	number energy = (*_f_hb)(p, q, false, true);
	if(energy <= MAX_BOND_CUTOFF) {
		_op.add_hb(q->index, p->index, energy);
	}
	energy += (*_f_ev)(p, q, false, true);
	energy += (*_f_cross)(p, q, false, true);
	energy += (*_f_coax)(p, q, false, true);
	if(_f_dh != nullptr) energy += (*_f_dh)(p, q, false, true);
	return energy;
}

void TrialBackend::_fast_forces() {
	_interaction->begin_energy_computation();
	for(auto p : _particles) {
		p->set_initial_forces(current_step(), _box.get());
	}
	_U = (number) 0;
	for(auto p : _particles) {
		for(auto &pair : p->affected) {
			if(pair.first == p) {
				_U += _interaction->pair_interaction_bonded(pair.first, pair.second, true, true);
			}
		}
		for(auto q : _lists->get_neigh_list(p)) {
			_U += _fast_pair(p, q);
		}
	}
}

void TrialBackend::_fast_step() {
	_op.reset();
	_first_step();
	if(!_lists->is_updated()) {
		_lists->global_update();
		_N_updates++;
	}
	_fast_forces();
	_second_step();
	_thermostat->apply(_particles, current_step());
	_op.fill_distance_parameters(_particles, _box.get());
}

void TrialBackend::capture(std::vector<double> &out) {
	out.resize((size_t) N() * DOUBLES_PER_PARTICLE);
	double *o = out.data();
	for(auto p : _particles) {
		int sh[3];
		p->get_pos_shift(sh);
		*o++ = p->pos.x;
		*o++ = p->pos.y;
		*o++ = p->pos.z;
		*o++ = sh[0];
		*o++ = sh[1];
		*o++ = sh[2];
		*o++ = p->orientation.v1.x;
		*o++ = p->orientation.v1.y;
		*o++ = p->orientation.v1.z;
		*o++ = p->orientation.v2.x;
		*o++ = p->orientation.v2.y;
		*o++ = p->orientation.v2.z;
		*o++ = p->orientation.v3.x;
		*o++ = p->orientation.v3.y;
		*o++ = p->orientation.v3.z;
		*o++ = p->vel.x;
		*o++ = p->vel.y;
		*o++ = p->vel.z;
		*o++ = p->L.x;
		*o++ = p->L.y;
		*o++ = p->L.z;
	}
}

void TrialBackend::restore(const std::vector<double> &state) {
	if(state.size() != (size_t) N() * DOUBLES_PER_PARTICLE) {
		throw oxDNAException("FFS: a state with %zu numbers does not fit a system of %d particles (%d numbers per particle)", state.size(), N(), DOUBLES_PER_PARTICLE);
	}
	const double *s = state.data();
	for(auto p : _particles) {
		p->pos = LR_vector(s[0], s[1], s[2]);
		p->set_pos_shift((int) s[3], (int) s[4], (int) s[5]);
		p->orientation.v1 = LR_vector(s[6], s[7], s[8]);
		p->orientation.v2 = LR_vector(s[9], s[10], s[11]);
		p->orientation.v3 = LR_vector(s[12], s[13], s[14]);
		p->vel = LR_vector(s[15], s[16], s[17]);
		p->L = LR_vector(s[18], s[19], s[20]);
		p->orientationT = p->orientation.get_transpose();
		p->set_positions();
		s += DOUBLES_PER_PARTICLE;
	}
}

void TrialBackend::_check_box() {
	const LR_vector &sides = _box->box_sides();
	auto differs = [](number a, number b) {
		return fabs(a - b) > 1.e-9 * fabs(b);
	};
	if(differs(sides.x, _box_x) || differs(sides.y, _box_y) || differs(sides.z, _box_z)) {
		throw oxDNAException("FFS: a configuration has a box (%g %g %g) different from the one of the loaded system (%g %g %g); all configurations of an FFS run must share one box", sides.x, sides.y, sides.z, _box_x, _box_y, _box_z);
	}
}

void TrialBackend::read_conf_file(const std::string &path) {
	_conf_input.close();
	_conf_input.clear();
	_conf_input.open(path.c_str());
	if(!_conf_input.good()) {
		throw oxDNAException("FFS: cannot read configuration file '%s'", path.c_str());
	}
	// read_next_configuration() adds to the periodic-image counters when it moves strands into the box; a configuration
	// read a second time must start from zero counters, as in a fresh process
	for(auto p : _particles) {
		p->set_pos_shift(0, 0, 0);
	}
	bool ok = false;
	try {
		ok = read_next_configuration(false);
	}
	catch(oxDNAException &e) {
		throw oxDNAException("FFS: configuration file '%s': %s", path.c_str(), e.what());
	}
	if(!ok) throw oxDNAException("FFS: configuration file '%s' is empty", path.c_str());
	_check_box();
}

void TrialBackend::write_conf_file(const std::string &path, long long step) {
	std::ofstream out(path.c_str());
	if(!out.good()) throw oxDNAException("FFS: cannot write configuration file '%s'", path.c_str());
	out.precision(17);
	const LR_vector &b = _box->box_sides();
	// the energy line is required by the format but ignored when a configuration is read
	out << "t = " << step << "\n";
	out << "b = " << b.x << " " << b.y << " " << b.z << "\n";
	out << "E = 0 0 0\n";
	for(auto p : _particles) {
		LR_vector ap = _box->get_abs_pos(p);
		LR_matrix oT = p->orientation.get_transpose();
		out << ap.x << " " << ap.y << " " << ap.z << " " << oT.v1.x << " " << oT.v1.y << " " << oT.v1.z << " " << oT.v3.x << " " << oT.v3.y << " " << oT.v3.z << " ";
		out << p->vel.x << " " << p->vel.y << " " << p->vel.z << " " << p->L.x << " " << p->L.y << " " << p->L.z << "\n";
	}
	out.close();
	if(!out.good()) throw oxDNAException("FFS: error while writing configuration file '%s'", path.c_str());
}

StopCondition TrialBackend::parse_condition(const std::string &name, const std::string &text) {
	StopCondition cond;
	cond.name = name;
	size_t start = 0;
	while(true) {
		size_t or_pos = text.find("||", start);
		std::string alt = text.substr(start, or_pos == std::string::npos ? std::string::npos : or_pos - start);
		// AND-ed expressions go one per line to parsed_condition
		std::string lines;
		size_t s2 = 0;
		while(true) {
			size_t and_pos = alt.find("&&", s2);
			std::string expr = alt.substr(s2, and_pos == std::string::npos ? std::string::npos : and_pos - s2);
			if(trimmed(expr).empty()) {
				throw oxDNAException("FFS: empty expression in condition '%s' = '%s'", name.c_str(), text.c_str());
			}
			lines += expr + "\n";
			if(and_pos == std::string::npos) break;
			s2 = and_pos + 2;
		}
		parsed_condition pc;
		if(!pc.parse_condition(lines.c_str(), &_op)) {
			throw oxDNAException("FFS: cannot parse condition '%s' = '%s': expressions are '<order parameter> <op> <value>' with op in < <= > >= == and the order parameters must be defined in the order parameters file", name.c_str(), text.c_str());
		}
		cond.alternatives.push_back(pc);
		if(or_pos == std::string::npos) break;
		start = or_pos + 2;
	}
	return cond;
}

// Utils::gaussian() keeps a second Gaussian number in a function-local static. A run that ends with that number pending
// would hand it to the next run, which then depends on what the process did before. A fresh oxDNA process starts with the
// cache empty, so it is emptied here: draw once; if the call consumed random numbers the cache is now full and one more
// call empties it, otherwise the first call already used (and emptied) the cache.
static double monotonic_seconds() {
	timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void clear_gaussian_cache() {
	unsigned short zero[3] = { 0, 0, 0 };
	unsigned short before[3];
	unsigned short *old = seed48(zero);
	memcpy(before, old, sizeof(before));
	seed48(before);
	Utils::gaussian();
	unsigned short *now = seed48(before);
	bool drew = memcmp(now, before, sizeof(before)) != 0;
	if(drew) Utils::gaussian();
}

std::string TrialBackend::run_trial(const std::vector<double> &state, const std::vector<StopCondition *> &stops, uint64_t seed, long long max_steps, bool refresh, long long &steps) {
	double t_start = monotonic_seconds();
	clear_gaussian_cache();
	srand48((long) seed);
	restore(state);
	_config_info->curr_step = 0;
	_lists->global_update(true);

	if(refresh) {
		_generate_vel();
	}
	else {
		for(auto p : _particles) {
			if(p->L.module() < 1.e-10) {
				throw oxDNAException("FFS: particle %d has no angular momentum in the starting state; use a configuration with momenta or refresh the velocities", p->index);
			}
		}
	}
	if(_reset_initial_com_momentum) _reset_momentum();

	_compute_forces();
	_op.fill_distance_parameters(_particles, _box.get());

	double t_loop = monotonic_seconds();
	seconds_setup += t_loop - t_start;

	// the loop below is the main loop of SimManager::run without output
	std::string event;
	steps = 0;
	while(steps < max_steps) {
		if(steps > 0 && steps % _fix_diffusion_every == 0) fix_diffusion();
		if(use_fast_step) _fast_step();
		else sim_step();
		increment_current_step();
		steps++;
		for(auto cond : stops) {
			for(auto &alt : cond->alternatives) {
				if(alt.eval_condition(&_op)) {
					event = cond->name;
					break;
				}
			}
			if(!event.empty()) break;
		}
		if(!event.empty()) break;
	}
	if(steps > 1 && steps % _fix_diffusion_every == 0) fix_diffusion();
	seconds_steps += monotonic_seconds() - t_loop;
	return event;
}

void TrialBackend::profile_steps(const std::vector<double> &state, uint64_t seed, long long n, double seconds[6]) {
	clear_gaussian_cache();
	srand48((long) seed);
	restore(state);
	_config_info->curr_step = 0;
	_lists->global_update(true);
	_generate_vel();
	_compute_forces();
	_op.fill_distance_parameters(_particles, _box.get());
	for(int k = 0; k < 6; k++) seconds[k] = 0.;
	for(long long i = 0; i < n; i++) {
		double t0 = monotonic_seconds();
		_op.reset();
		_first_step();
		double t1 = monotonic_seconds();
		if(!_lists->is_updated()) {
			_lists->global_update();
		}
		double t2 = monotonic_seconds();
		if(use_fast_step) _fast_forces();
		else _ffs_compute_forces();
		double t3 = monotonic_seconds();
		_second_step();
		double t4 = monotonic_seconds();
		_thermostat->apply(_particles, current_step());
		double t5 = monotonic_seconds();
		_op.fill_distance_parameters(_particles, _box.get());
		double t6 = monotonic_seconds();
		increment_current_step();
		seconds[0] += t1 - t0;
		seconds[1] += t2 - t1;
		seconds[2] += t3 - t2;
		seconds[3] += t4 - t3;
		seconds[4] += t5 - t4;
		seconds[5] += t6 - t5;
	}
}

// ---------------------------------------------------------------------------------------------------------------------
// OxdnaEngine
// ---------------------------------------------------------------------------------------------------------------------
OxdnaEngine::OxdnaEngine(input_file &inp, const std::map<std::string, std::string> &conditions, const OxdnaEngineOptions &opt) :
				_opt(opt) {
	int seed = 1;
	getInputInt(&inp, "seed", &seed, 0);
	srand48(seed);

	_backend = std::make_shared<TrialBackend>();
	_backend->get_settings(inp);
	_backend->init();

	for(auto &c : conditions) {
		_conditions[c.first] = _backend->parse_condition(c.first, c.second);
	}
	if(_opt.store.empty()) throw oxDNAException("FFS: the oxDNA engine needs a store directory");
	make_parent_dirs(_opt.store + "/x");
}

OxdnaEngine::~OxdnaEngine() {
}

std::string OxdnaEngine::_path(const std::string &handle) const {
	if(!handle.empty() && handle[0] == '/') return handle;
	return _opt.store + "/" + handle;
}

void OxdnaEngine::_cache_insert(const std::string &abs_path, const State &s) {
	size_t bytes = s->size() * sizeof(double);
	auto it = _cache.find(abs_path);
	if(it != _cache.end()) {
		_cache_used -= it->second->size() * sizeof(double);
		_cache_order.remove(abs_path);
		_cache.erase(it);
	}
	while(!_cache_order.empty() && _cache_used + bytes > _opt.cache_bytes) {
		auto victim = _cache.find(_cache_order.front());
		_cache_used -= victim->second->size() * sizeof(double);
		_cache.erase(victim);
		_cache_order.pop_front();
	}
	_cache[abs_path] = s;
	_cache_order.push_back(abs_path);
	_cache_used += bytes;
}

State OxdnaEngine::_cached(const std::string &abs_path) {
	auto it = _cache.find(abs_path);
	if(it != _cache.end()) return it->second;
	_backend->read_conf_file(abs_path);
	auto v = std::make_shared<std::vector<double> >();
	_backend->capture(*v);
	State s = v;
	_cache_insert(abs_path, s);
	return s;
}

State OxdnaEngine::load(const Json &handle) {
	if(!handle.is_string()) throw oxDNAException("FFS: an oxDNA state handle must be a file name, got %s", handle.dump().c_str());
	return _cached(_path(handle.as_string()));
}

Json OxdnaEngine::persist(const State &state, const std::string &key) {
	std::string rel = key + ".dat";
	std::string path = _path(rel);
	make_parent_dirs(path);
	std::string tmp = path + ".tmp" + std::to_string((long long) getpid());
	_backend->restore(*state);
	_backend->write_conf_file(tmp, 0);
	if(rename(tmp.c_str(), path.c_str()) != 0) {
		throw oxDNAException("FFS: cannot move '%s' to '%s': %s", tmp.c_str(), path.c_str(), strerror(errno));
	}
	// the stored file is the canonical state: everybody who loads this handle, here or in another process, gets what
	// the file parses to, so a resumed run and an uninterrupted run continue from identical states
	_cache.erase(path);
	_cache_order.remove(path);
	_cached(path);
	return Json(rel);
}

void OxdnaEngine::write_state(const State &state, const std::string &path) {
	_backend->restore(*state);
	_backend->write_conf_file(path, 0);
}

RunResult OxdnaEngine::run(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh) {
	return _opt.fork_per_run ? _run_forked(start, stops, seed, max_steps, refresh) : _run_inproc(start, stops, seed, max_steps, refresh);
}

RunResult OxdnaEngine::_run_inproc(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh) {
	std::vector<StopCondition *> conds;
	for(auto &n : stops) {
		auto it = _conditions.find(n);
		if(it == _conditions.end()) throw oxDNAException("FFS: unknown stop condition '%s'", n.c_str());
		conds.push_back(&it->second);
	}
	double t0 = process_cpu_seconds();
	RunResult res;
	res.event = _backend->run_trial(*start, conds, seed, max_steps, refresh, res.steps);
	auto v = std::make_shared<std::vector<double> >();
	_backend->capture(*v);
	res.state = v;
	res.cpu_s = process_cpu_seconds() - t0;
	return res;
}

namespace {

bool read_all(int fd, void *buf, size_t n) {
	char *p = (char *) buf;
	while(n > 0) {
		ssize_t r = read(fd, p, n);
		if(r < 0 && errno == EINTR) continue;
		if(r <= 0) return false;
		p += r;
		n -= r;
	}
	return true;
}

bool write_all(int fd, const void *buf, size_t n) {
	const char *p = (const char *) buf;
	while(n > 0) {
		ssize_t r = write(fd, p, n);
		if(r < 0 && errno == EINTR) continue;
		if(r <= 0) return false;
		p += r;
		n -= r;
	}
	return true;
}

}

RunResult OxdnaEngine::_run_forked(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh) {
	int fds[2];
	if(pipe(fds) != 0) throw oxDNAException("FFS: pipe() failed: %s", strerror(errno));
	pid_t pid = fork();
	if(pid < 0) {
		close(fds[0]);
		close(fds[1]);
		throw oxDNAException("FFS: fork() failed: %s", strerror(errno));
	}
	if(pid == 0) {
		close(fds[0]);
		long long hdr[4] = { 0, 0, 0, 0 }; // ok flag (1 = result, 0 = error), steps, number of doubles, text length
		double cpu = 0.;
		std::string text;
		std::shared_ptr<const std::vector<double> > st;
		try {
			RunResult r = _run_inproc(start, stops, seed, max_steps, refresh);
			hdr[0] = 1;
			hdr[1] = r.steps;
			hdr[2] = (long long) r.state->size();
			text = r.event;
			cpu = r.cpu_s;
			st = r.state;
		}
		catch(std::exception &e) {
			text = e.what();
		}
		hdr[3] = (long long) text.size();
		bool ok = write_all(fds[1], hdr, sizeof(hdr)) && write_all(fds[1], &cpu, sizeof(cpu)) && write_all(fds[1], text.data(), text.size());
		if(ok && st) ok = write_all(fds[1], st->data(), st->size() * sizeof(double));
		close(fds[1]);
		_exit(ok ? 0 : 2);
	}
	close(fds[1]);
	long long hdr[4];
	double cpu = 0.;
	bool ok = read_all(fds[0], hdr, sizeof(hdr)) && read_all(fds[0], &cpu, sizeof(cpu));
	std::string text;
	std::shared_ptr<std::vector<double> > st;
	if(ok) {
		text.resize((size_t) hdr[3]);
		ok = read_all(fds[0], &text[0], text.size());
		if(ok && hdr[0] == 1) {
			st = std::make_shared<std::vector<double> >((size_t) hdr[2]);
			ok = read_all(fds[0], st->data(), st->size() * sizeof(double));
		}
	}
	close(fds[0]);
	int status = 0;
	waitpid(pid, &status, 0);
	if(!ok) throw oxDNAException("FFS: the forked trial process died without a result (status %d)", status);
	if(hdr[0] != 1) throw oxDNAException("FFS: a forked trial failed: %s", text.c_str());
	RunResult r;
	r.event = text;
	r.steps = hdr[1];
	r.state = st;
	r.cpu_s = cpu;
	return r;
}

}
