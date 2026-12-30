/**
 * @file    FFSDriver.h
 *
 * Phases of an FFS run (flux, stages, committor, report) over independent replicas, driven by an oxDNA-style input file.
 * See docs/source/ffs_tool.md for the input keys and the files that are written.
 */
#ifndef FFSDRIVER_H_
#define FFSDRIVER_H_

#include "FFSAlgorithms.h"
#include "FFSCommon.h"

#include <fstream>
#include <map>
#include <memory>
#include <set>

struct input_file;

namespace oxffs {

struct DriverConfig {
	std::string engine; // "toy" or "oxdna"
	std::string workdir;
	long long seed = 1;
	int replicas = 1;
	int walkers = 4;
	int workers = 1;
	std::vector<int> replica_list;
	double max_wall_s = 0.;
	bool do_fsync = true;
	bool restart_flux = false;
	/// draw new velocities at the start of every stage trial (biases the stage probabilities of inertial dynamics)
	bool stage_refresh_velocities = false;
	FluxParameters flux;
	std::vector<long long> trials;
	long long stage_max_steps = 1000000000LL;
	int only_stage = -1;
	int committor_interface = -1;
	long long committor_confs = 0, committor_shots = 0, committor_max_steps = 1000000000LL;
	int n_boot = 2000;
	int n_mc = 20000;
	int n_interfaces = 0;
};

DriverConfig read_driver_config(input_file &inp);

class Driver {
public:
	Driver(const DriverConfig &cfg, Engine &engine, const Json &start);

	void phase_flux();
	void phase_stages();
	void phase_committor();
	/// Computes all estimates from the files, writes report.json and report.txt, returns the text.
	std::string phase_report();

private:
	void _log(const char *fmt, ...);
	void _record(const std::string &file, const Json &rec);
	/// fsync the files written since the last call (at most once per second while records arrive, and at the end of a phase)
	void _sync_files(bool force);
	std::vector<std::vector<Json> > _flux_records(int rep);
	std::vector<Json> _pool(int rep, int interface);
	double _deadline() const;

	DriverConfig _cfg;
	Engine &_engine;
	Ladder _ladder;
	Json _start;
	std::ofstream _logfile;
	size_t _records_seen = 0;
	std::vector<std::string> _warnings;
	std::set<std::string> _dirty;
	double _last_sync = 0.;
};

}

#endif /* FFSDRIVER_H_ */
