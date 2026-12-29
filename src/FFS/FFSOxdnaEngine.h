/**
 * @file    FFSOxdnaEngine.h
 *
 * FFS engine that runs the oxDNA FFS_MD CPU backend inside the FFS process.
 *
 * The Python driver starts one oxDNA process per trial. Most of the time of a short trial then goes into process start-up,
 * topology and configuration parsing and the first neighbour-list build, not into integration. This engine loads the
 * system once (TrialBackend, a thin subclass of FFS_MD_CPUBackend) and, for every trial, only
 *   1. restores the particles from an in-memory State (positions, orientations, momenta),
 *   2. reseeds drand48 and clears the cached second Gaussian of Utils::gaussian(), so that a trial is a pure function of
 *      (state, seed) and equals what a fresh oxDNA process would do,
 *   3. rebuilds the neighbour lists, draws new momenta if requested and computes the initial forces,
 *   4. steps the backend and evaluates the stop conditions after every step.
 * A second mode (`fork_per_run`) forks a child of the loaded process for every trial: the process-per-trial reference that
 * avoids parsing but pays fork and state transfer; it is used for the benchmarks and as an independent check.
 *
 * Existing classes are not modified: TrialBackend only adds methods. Stop conditions use the same expression syntax as the
 * ffs_file ("d1 <= 2.0", "nb >= 1"), with `&&` for AND and `||` for OR.
 */
#ifndef FFSOXDNAENGINE_H_
#define FFSOXDNAENGINE_H_

#include "FFSCommon.h"

#include "../Backends/FFS_MD_CPUBackend.h"

#include <list>
#include <map>
#include <unordered_map>

namespace oxffs {

/// One named stop condition: an OR of alternatives, each an AND of order-parameter expressions.
struct StopCondition {
	std::string name;
	std::vector<parsed_condition> alternatives;
};

class TrialBackend: public FFS_MD_CPUBackend {
public:
	TrialBackend() {}

	void init() override;

	/// number of doubles per particle in a State
	static constexpr int DOUBLES_PER_PARTICLE = 21;

	/// Copies the dynamical variables of all particles to `out`.
	void capture(std::vector<double> &out);
	/// Restores the particles from a vector made by capture().
	void restore(const std::vector<double> &state);
	/// Reads an oxDNA text configuration (with or without momenta) into the particles.
	void read_conf_file(const std::string &path);
	/// Writes the particles in the oxDNA text configuration format with 17 significant digits.
	void write_conf_file(const std::string &path, long long step);

	/// Parses "expr && expr || expr" into a condition on the order parameters of this backend.
	StopCondition parse_condition(const std::string &name, const std::string &text);

	/// Runs one trial from `state`; the final state is left in the particles (use capture()).
	std::string run_trial(const std::vector<double> &state, const std::vector<StopCondition *> &stops, uint64_t seed, long long max_steps, bool refresh, long long &steps);

	int n_particles() { return N(); }

	/**
	 * Profiling only: n steps from `state`, with FFS_MD_CPUBackend::sim_step() unrolled and every part timed. Fills
	 * seconds[0..5] = first half step and position update, neighbour-list check and rebuild, forces (including the
	 * order-parameter bookkeeping of the FFS force loop), second half step, thermostat, order-parameter distances.
	 * It repeats the code of sim_step() and exists only for the benchmark of docs/source/ffs_tool.md.
	 */
	void profile_steps(const std::vector<double> &state, uint64_t seed, long long n, double seconds[6]);

	/// Use fast_step() instead of FFS_MD_CPUBackend::sim_step() in run_trial() (default true); results are identical.
	bool use_fast_step = true;

	/// accumulated wall time of the phases of run_trial() (profiling): restore + lists + momenta + first forces, and stepping
	double seconds_setup = 0., seconds_steps = 0.;

private:
	void _check_box();
	void _setup_fast_terms();
	number _fast_pair(BaseParticle *p, BaseParticle *q);
	void _fast_forces();
	/// FFS_MD_CPUBackend::sim_step() with the force loop of _fast_forces()
	void _fast_step();

	// energy terms of the non-bonded interaction, looked up once (the backend looks them up in a std::map for every pair and
	// term, and repeats three dynamic_casts per pair)
	const BaseInteraction::energy_function *_f_hb = nullptr, *_f_ev = nullptr, *_f_cross = nullptr, *_f_coax = nullptr, *_f_dh = nullptr;

	number _box_x = 0., _box_y = 0., _box_z = 0.;
	int _fix_diffusion_every = 100000;
};

struct OxdnaEngineOptions {
	/// directory below which persisted states are stored (handles are paths relative to it)
	std::string store;
	/// fork a child of the loaded process for every run instead of re-initialising in place
	bool fork_per_run = false;
	/// upper bound of the memory used by the cache of parsed states
	size_t cache_bytes = 512ull << 20;
};

class OxdnaEngine: public Engine {
public:
	/**
	 * @param inp complete oxDNA input (sim_type = FFS_MD, backend = CPU, output files to /dev/null)
	 * @param conditions name -> condition text of all stop conditions that runs may ask for
	 */
	OxdnaEngine(input_file &inp, const std::map<std::string, std::string> &conditions, const OxdnaEngineOptions &opt);
	~OxdnaEngine();

	RunResult run(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh) override;
	State load(const Json &handle) override;
	Json persist(const State &state, const std::string &key) override;

	/// Writes a state as an oxDNA text configuration (diagnostics and tests).
	void write_state(const State &state, const std::string &path);

	TrialBackend &backend() { return *_backend; }
	int n_particles() { return _backend->n_particles(); }

private:
	RunResult _run_inproc(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh);
	RunResult _run_forked(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh);
	std::string _path(const std::string &handle) const;
	State _cached(const std::string &abs_path);
	void _cache_insert(const std::string &abs_path, const State &s);

	std::shared_ptr<TrialBackend> _backend;
	std::map<std::string, StopCondition> _conditions;
	OxdnaEngineOptions _opt;
	std::unordered_map<std::string, State> _cache;
	std::list<std::string> _cache_order;
	size_t _cache_used = 0;
};

}

#endif /* FFSOXDNAENGINE_H_ */
