/**
 * @file    FFSCommon.h
 *
 * Types shared by the pieces of the FFS tool (oxDNA_ffs):
 *  - the Engine interface (what the driver needs from a dynamics engine),
 *  - the Ladder (names of the stop conditions A, L0 ... Ln),
 *  - deterministic seeds, a small RNG wrapper and the jsonl restart-file helpers.
 *
 * The interface mirrors the Python reference (utils/ffs/ffs_core.py) one to one so that the C++ driver can be validated
 * against it: an engine runs from a state until the first of a list of named stop conditions holds (conditions are
 * evaluated after every step, never before the first one) or until max_steps is reached.
 */
#ifndef FFSCOMMON_H_
#define FFSCOMMON_H_

#include "FFSJson.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace oxffs {

/// Engine state: a flat vector of doubles that only the engine that produced it can interpret (toy: x, y; oxDNA: the
/// positions, orientations and momenta of all particles). It is immutable once created and cheap to share.
using State = std::shared_ptr<const std::vector<double> >;

struct RunResult {
	/// name of the stop condition that fired; empty if max_steps was reached
	std::string event;
	long long steps = 0;
	State state;
	/// CPU seconds spent in the run
	double cpu_s = 0.;
};

class Engine {
public:
	virtual ~Engine() {}

	/**
	 * Runs from `start` until one of `stops` holds. `refresh` regenerates the momenta from the thermal distribution
	 * (stage trials and committor shots); continuing trajectories pass false.
	 */
	virtual RunResult run(const State &start, const std::vector<std::string> &stops, uint64_t seed, long long max_steps, bool refresh) = 0;

	/// Turns a durable handle (a path relative to the store, or coordinates) into a state.
	virtual State load(const Json &handle) = 0;

	/// Makes a state durable and returns its handle. Subsequent load(handle) returns the stored (canonical) state.
	virtual Json persist(const State &state, const std::string &key) = 0;
};

/// Names of the stop conditions known to the engine: "A" and "L0" ... "Ln" ("Ln" is the final state B).
struct Ladder {
	std::string A = "A";
	std::vector<std::string> names;

	explicit Ladder(int n_interfaces);
	int n_stages() const { return (int) names.size() - 1; }
	const std::string &B() const { return names.back(); }
};

/// Copy of s without leading and trailing white space (Utils::trim works in place).
inline std::string trimmed(const std::string &s) {
	size_t b = s.find_first_not_of(" \t\r\n");
	if(b == std::string::npos) return "";
	return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

/// CPU time of the calling process in seconds.
double process_cpu_seconds();

/// Wall-clock time in seconds since the epoch.
double wall_seconds();

/// Deterministic 31-bit seed from integers (splitmix64 chain). The Python driver uses numpy's SeedSequence, so the two
/// drivers draw different random numbers for the same (seed, replica, stage, trial); statistics are equivalent.
uint64_t make_seed(std::initializer_list<long long> ints);

/// 64-bit Mersenne twister seeded from a seed made by make_seed.
class Rng {
public:
	explicit Rng(uint64_t seed) : _gen(seed) {}
	/// uniform double in [0, 1) with 53 random bits
	double uniform() { return (_gen() >> 11) * (1.0 / 9007199254740992.0); }
	/// uniform integer in [0, n)
	size_t below(size_t n) { return std::uniform_int_distribution<size_t>(0, n - 1)(_gen); }
	std::mt19937_64 &gen() { return _gen; }

private:
	std::mt19937_64 _gen;
};

/// Appends one line to a jsonl file. The line is written with a single write() on an O_APPEND descriptor (complete lines
/// only, so a killed process leaves at most a torn last line, which read_jsonl ignores).
void append_jsonl(const std::string &path, const Json &rec, bool do_fsync);

/// Reads all complete records of a jsonl file (a missing file is an empty list, a torn or malformed line is skipped).
std::vector<Json> read_jsonl(const std::string &path);

/// Creates the directory of a file (and its parents) if needed.
void make_parent_dirs(const std::string &path);

/// Pseudo file name of a record that carries a warning ({"msg": text}) for the coordinator instead of data for a file.
extern const char *const WARNING_FILE;

/// Receives the records produced by a task. In a process farm the sink forwards them to the coordinator, which is the
/// only writer of the stage and committor files.
class RecordSink {
public:
	virtual ~RecordSink() {}
	virtual void emit(const std::string &file, const Json &rec) = 0;
};

}

#endif /* FFSCOMMON_H_ */
