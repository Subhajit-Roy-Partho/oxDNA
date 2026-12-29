/**
 * @file    FFSFarm.h
 *
 * Process farm for independent FFS tasks (flux walkers, stage trials, committor shots).
 *
 * The coordinator forks N worker processes, hands out task indices as workers become free (so long and short trials
 * balance) and is the only process that writes the jsonl files: workers send their records through a pipe. The workers are
 * forked AFTER the engine has loaded the system and the pools are known, so they share all of that copy-on-write and need
 * no start-up work. A worker that fails or dies stops the farm with an error; completed records are already on disk, so the
 * run is resumed by starting the same command again.
 * With n_workers <= 0 the tasks run one after the other in the calling process (debugging, valgrind, tiny runs).
 * Multi-node use: independent replicas are independent runs; start one process per node with a different
 * `ffs_replica_list` in the same work directory. An MPI transport is not implemented.
 */
#ifndef FFSFARM_H_
#define FFSFARM_H_

#include "FFSCommon.h"

#include <functional>

namespace oxffs {

class Farm {
public:
	/// Executed in a worker for one task; records are sent through the sink.
	using WorkFn = std::function<void(size_t task, RecordSink &sink)>;
	/// Executed in the coordinator for every record (file name relative to the work directory).
	using RecordFn = std::function<void(const std::string &file, const Json &rec)>;

	/**
	 * Runs tasks 0..n_tasks-1. No task is handed out after `deadline` (seconds since the epoch, 0 = none).
	 * @return the number of tasks that were started
	 */
	static size_t run(int n_workers, size_t n_tasks, const WorkFn &work, const RecordFn &on_record, double deadline);
};

}

#endif /* FFSFARM_H_ */
