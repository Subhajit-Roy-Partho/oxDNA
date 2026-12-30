/**
 * @file    FFSAlgorithms.h
 *
 * The direct-FFS algorithms (Allen, Frenkel, ten Wolde, J. Chem. Phys. 124, 194111 (2006)), written against the Engine
 * interface. C++ port of run_flux_walker, run_flux_restart, run_stage and run_committor of utils/ffs/ffs_core.py.
 *
 *  - flux: a continuing trajectory made of cycles. A cycle is a forward leg from A until L0 is reached (the crossing is
 *    stored) followed by a back leg until A is reached again. If the back leg reaches B first, the trajectory is rewound
 *    to the A configuration that started the cycle (the time up to the B hit counts, nothing after it). The flux is the
 *    number of crossings divided by the counted time.
 *  - restart flux (the scheme of examples/OXPY_FFS): every crossing is the first arrival at L0 of a fresh run from one
 *    configuration in A; flux = 1 / mean first-arrival time.
 *  - stage trial: a run from a uniformly chosen configuration of the pool of interface L_i, with fresh momenta, that stops
 *    at L_{i+1} (success) or A (failure).
 *  - committor shot: a run from a configuration of an interface until B or A.
 *
 * Every function appends finished work as jsonl records through a RecordSink and skips what is already recorded, so a
 * killed run resumes at cycle (flux) or trial (stages, committor) granularity.
 * Seeds are a deterministic function of (base seed, replica, walker/stage, trial/cycle, leg).
 */
#ifndef FFSALGORITHMS_H_
#define FFSALGORITHMS_H_

#include "FFSCommon.h"

#include <stdexcept>

namespace oxffs {

/// Raised when a flux walker cannot start (the start configuration is not in A).
class StallError: public std::runtime_error {
public:
	explicit StallError(const std::string &what) : std::runtime_error(what) {}
};

struct FluxParameters {
	long long n_cycles = 100; ///< cycles (crossings) per walker
	long long warmup_steps = 0;
	long long leg_steps = 1000000000LL;
	long long max_total_steps = 1000000000000LL;
	/// condition that ends the back leg; anything but A is the deliberately wrong rule of the negative control
	std::string back_target;
	/// wall-clock deadline (seconds since the epoch, 0 = none): no new cycle starts after it
	double deadline = 0.;
};

std::string flux_file(int rep, int walker);
std::string stage_file(int rep, int stage);
std::string committor_file(int interface);

/// Continuing-trajectory flux walker; returns all records of the walker (old and new).
std::vector<Json> run_flux_walker(Engine &engine, const Ladder &ladder, const Json &start, int rep, int walker, const FluxParameters &fp, const std::string &workdir, long long seed0, RecordSink &sink);

/// Flux by independent restarts from `start` (n_cycles crossings).
std::vector<Json> run_flux_restart(Engine &engine, const Ladder &ladder, const Json &start, int rep, int walker, const FluxParameters &fp, const std::string &workdir, long long seed0, RecordSink &sink);

/// One trial of stage i from the pool; returns the record that is also emitted to the sink.
Json run_stage_trial(Engine &engine, const Ladder &ladder, int stage, const std::vector<Json> &pool, int rep, int trial, long long seed0, long long max_steps, RecordSink &sink, bool refresh_velocities = false);

/// The configurations (indices into the pool) used by the committor test: n_confs distinct ones, deterministic in seed0.
std::vector<size_t> committor_selection(size_t pool_size, size_t n_confs, long long seed0);

/// One committor shot (conf index c of the pool, shot number s).
Json run_committor_shot(Engine &engine, const Ladder &ladder, const std::vector<Json> &pool, int interface, size_t c, int shot, long long seed0, long long max_steps, RecordSink &sink);

}

#endif /* FFSALGORITHMS_H_ */
