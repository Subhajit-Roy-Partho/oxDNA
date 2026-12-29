/**
 * @file Adaptive.h
 *
 * Adaptive sampling driver: rounds of (select start states -> launch many short oxDNA runs ->
 * read their features -> refit the discretisation), port of utils/enh_msm/adaptive.py plus the
 * process farm that keeps all cores / GPUs busy.
 *
 * Start-state strategies (Bowman, Ensign, Pande 2010 for least_counts):
 *   least_counts    greedy, repeatedly the state with the fewest frames (virtual +1 per pick)
 *   inverse_counts  state drawn with probability proportional to 1 / frames
 *   uniform_states  state drawn uniformly among the populated states
 *   population      state drawn proportionally to its frames (= restart from a random frame)
 *   initial         cycle through the start frames of the seed runs (the non-adaptive baseline)
 *
 * Launchers: "local" starts the runs itself from a pool of threads (one per slot, `nice`d); with
 * `gpus` and `runs_per_gpu` set, slot s gets CUDA_VISIBLE_DEVICES = gpus[s / runs_per_gpu] so that
 * several runs share one GPU (use NVIDIA MPS: its environment variables are inherited).
 * "commands" only writes one shell command per run to <workdir>/rNNNN/jobs.txt and waits until
 * every run has written its `done` marker, so that a batch scheduler (job array, MPI launcher
 * such as `mpirun ... xargs`) can execute them.
 */
#ifndef MSM_ADAPTIVE_H_
#define MSM_ADAPTIVE_H_

#include "Features.h"
#include "KMeans.h"
#include "Markov.h"

#include <random>
#include <string>
#include <vector>

namespace msm {

enum class Strategy { LEAST_COUNTS, INVERSE_COUNTS, UNIFORM_STATES, POPULATION, INITIAL };

Strategy parse_strategy(const std::string &name);

/// State index for each of n new runs. Only states with counts > 0 can be chosen.
std::vector<int> select_starts(Strategy strategy, const std::vector<long long> &counts, int n, std::mt19937_64 &rng);

struct Job {
	std::string dir;      ///< run directory (contains `input`)
	std::string command;  ///< shell command run inside dir
};

struct FarmSettings {
	std::string launcher = "local";   ///< local | commands
	int n_slots = 4;                  ///< concurrent runs (local launcher without GPUs)
	std::vector<int> gpus;            ///< GPU ids; empty = CPU runs
	int runs_per_gpu = 1;             ///< concurrent runs per GPU (slots = gpus * runs_per_gpu)
	int nice = 19;
	int poll_seconds = 20;            ///< commands launcher: how often to look for done markers
};

/// Run all jobs; throws oxDNAException if a job fails (non-zero exit) or, for the commands launcher, never finishes.
void run_jobs(const std::vector<Job> &jobs, const FarmSettings &farm, const std::string &batch_dir);

struct AdaptiveSettings {
	std::string oxdna_binary = "oxDNA";
	std::string template_input;                     ///< input file with @SEED@, @CONF@, @STEPS@ and optional @NAME@ placeholders
	std::vector<std::pair<std::string, std::string>> substitutions;
	std::vector<std::string> extra_files;           ///< copied into every run directory (topology, parameter files)
	std::string workdir;
	std::string topology;                           ///< used for the number of nucleotides
	Strategy strategy = Strategy::LEAST_COUNTS;
	int rounds = 1;
	int runs_per_round = 100;
	long long steps = 100000;
	int n_clusters = 100;
	int lag = 8;
	double frame_dt = 1.;
	unsigned long long seed = 1;
	int n_threads = 4;
	std::string trajectory_file = "trajectory.dat";
	FeatureSpec features;
	std::string rmsd_reference;
	std::vector<std::string> seed_runs;             ///< existing run directories that start the data set
	FarmSettings farm;
};

class AdaptiveCampaign {
public:
	explicit AdaptiveCampaign(const AdaptiveSettings &s);
	/// load seed runs and every run listed in <workdir>/runs.list (resume), then run the missing rounds
	void run();

	size_t n_runs() const { return _runs.size(); }

private:
	struct RunInfo {
		std::string dir;
		int round;
		unsigned long long seed;
		int start_state;
		std::string start_ref;
	};

	AdaptiveSettings _s;
	std::mt19937_64 _rng;
	int _n_particles = 0;
	Frame _reference;
	bool _has_reference = false;
	std::vector<RunInfo> _runs;
	FeatureSet _features;
	int _round = 0;
	unsigned long long _next_seed;

	void add_run(const RunInfo &info);
	void load_state();
	void step();
	void append_runs_list(const RunInfo &info) const;
};

}

#endif /* MSM_ADAPTIVE_H_ */
