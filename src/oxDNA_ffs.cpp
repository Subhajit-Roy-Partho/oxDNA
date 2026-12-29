/**
 * @file    oxDNA_ffs.cpp
 *
 * oxDNA_ffs: direct forward flux sampling driver (flux, stages, committor, report) for oxDNA and for a lattice toy.
 *
 *     oxDNA_ffs input_file [phase ...] [key=value ...]
 *
 * The input file is an ordinary oxDNA input file (the model keys such as interaction_type, T, dt, thermostat, topology,
 * conf_file, order_parameters_file are those of an FFS_MD simulation) plus the ffs_* keys documented in
 * docs/source/ffs_tool.md. Relative paths are relative to the directory of the input file. The tool needs neither
 * Python nor oxpy at run time.
 */
#include "defs.h"
#include "FFS/FFSDriver.h"
#include "FFS/FFSOxdnaEngine.h"
#include "FFS/FFSToyEngine.h"
#include "Utilities/Logger.h"
#include "Utilities/Timings.h"
#include "Utilities/Utils.h"
#include "Utilities/oxDNAException.h"

#include <climits>
#include <cstdlib>
#include <iostream>
#include <set>
#include <sys/resource.h>
#include <unistd.h>

using namespace oxffs;

namespace {

std::string absolute_path(const std::string &p) {
	char buf[PATH_MAX];
	if(realpath(p.c_str(), buf) == nullptr) throw oxDNAException("Cannot resolve the path '%s'", p.c_str());
	return buf;
}

ToyParameters read_toy(input_file &inp) {
	ToyParameters t;
	getInputInt(&inp, "toy_L", &t.L, 0);
	getInputDouble(&inp, "toy_barrier", &t.barrier, 0);
	getInputDouble(&inp, "toy_coupling", &t.coupling, 0);
	getInputDouble(&inp, "toy_p_y", &t.p_y, 0);
	getInputInt(&inp, "toy_xA", &t.xA, 0);
	getInputDouble(&inp, "toy_width", &t.width, 0);
	getInputDouble(&inp, "toy_shift", &t.shift, 0);
	std::string lv;
	if(getInputString(&inp, "toy_levels", lv, 0) == KEY_FOUND) {
		t.levels.clear();
		for(auto &s : Utils::split(lv, ',')) t.levels.push_back(atoi(s.c_str()));
	}
	return t;
}

// keys of the user input that must not reach the embedded FFS_MD backend: they would add outputs, external forces or
// restart machinery that make no sense for trials of a few thousand steps (the Python driver drops the same ones)
bool dropped_for_engine(const std::string &key) {
	static const std::set<std::string> drop = { "external_forces", "external_forces_file", "log_file", "debug", "reload_from", "checkpoint_every",
			"checkpoint_file", "checkpoint_trajectory", "lastconf_file_bin", "print_reduced_conf_every", "reduced_conf_output_dir",
			"equilibration_steps", "confs_to_skip", "bytes_to_skip", "binary_initial_conf" };
	return key.compare(0, 4, "ffs_") == 0 || key.compare(0, 12, "data_output_") == 0 || drop.count(key) > 0;
}


/**
 * Diagnostic phase "trial": runs the engine `ffs_trial_repeat` times (default 1) from `ffs_trial_conf` (default: the start
 * configuration) with seeds ffs_trial_seed + i, for at most ffs_trial_steps steps or until a condition of
 * ffs_trial_stops (comma-separated names, default none) holds, and prints event, steps and timings. With one repeat and
 * ffs_trial_out the final configuration is written (oxDNA engine). Used by the tests that compare the engine with the oxDNA
 * binary and by the benchmarks.
 */
void run_trial_phase(input_file &inp, Engine &engine, const Json &start, const DriverConfig &cfg) {
	std::string conf;
	int seed = 1, repeat = 1;
	bool refresh = true;
	std::string stops_txt, out;
	getInputInt(&inp, "ffs_trial_seed", &seed, 0);
	getInputInt(&inp, "ffs_trial_repeat", &repeat, 0);
	getInputBool(&inp, "ffs_trial_refresh", &refresh, 0);
	getInputString(&inp, "ffs_trial_stops", stops_txt, 0);
	getInputString(&inp, "ffs_trial_out", out, 0);
	long long steps = 1000;
	{
		std::string v;
		if(getInputString(&inp, "ffs_trial_steps", v, 0) == KEY_FOUND) steps = (long long) atof(v.c_str());
	}
	std::vector<std::string> stops;
	for(auto &s : Utils::split(stops_txt, ',')) {
		if(!trimmed(s).empty()) stops.push_back(trimmed(s));
	}
	Json handle = start;
	if(getInputString(&inp, "ffs_trial_conf", conf, 0) == KEY_FOUND) handle = cfg.engine == "toy" ? Json::parse(conf) : Json(absolute_path(conf));
	State s0 = engine.load(handle);
	bool profile = false;
	getInputBool(&inp, "ffs_trial_profile", &profile, 0);
	if(profile) {
		auto ox = dynamic_cast<OxdnaEngine *>(&engine);
		if(!ox) throw oxDNAException("ffs_trial_profile needs the oxdna engine");
		double sec[6];
		ox->backend().profile_steps(*s0, (uint64_t) seed, steps, sec);
		double tot = 0.;
		for(double x : sec) tot += x;
		const char *names[6] = { "first half step + positions", "neighbour lists", "forces", "second half step", "thermostat", "order-parameter distances" };
		printf("profile: %lld steps, %.3f s, %.1f us/step\n", steps, tot, 1e6 * tot / steps);
		for(int k = 0; k < 6; k++) printf("profile: %-28s %8.3f s %5.1f %%\n", names[k], sec[k], 100. * sec[k] / tot);
		return;
	}
	long long total_steps = 0;
	auto rusage_seconds = []() {
		rusage a, b;
		getrusage(RUSAGE_SELF, &a);
		getrusage(RUSAGE_CHILDREN, &b);
		return a.ru_utime.tv_sec + a.ru_stime.tv_sec + b.ru_utime.tv_sec + b.ru_stime.tv_sec + 1e-6 * (a.ru_utime.tv_usec + a.ru_stime.tv_usec + b.ru_utime.tv_usec + b.ru_stime.tv_usec);
	};
	double t0 = wall_seconds(), cpu = 0., cpu0 = rusage_seconds();
	std::string event;
	long long last_steps = 0;
	State last;
	for(int i = 0; i < repeat; i++) {
		RunResult r = engine.run(s0, stops, (uint64_t) (seed + i), steps, refresh);
		total_steps += r.steps;
		cpu += r.cpu_s;
		event = r.event;
		last_steps = r.steps;
		last = r.state;
	}
	double wall = wall_seconds() - t0;
	double cpu_all = rusage_seconds() - cpu0;
	printf("trial: cpu_incl_children_s=%.6f cpu_per_trial_ms=%.4f wall_per_trial_ms=%.4f\n", cpu_all, 1e3 * cpu_all / repeat, 1e3 * wall / repeat);
	printf("trial: event=%s steps=%lld trials=%d total_steps=%lld wall_s=%.6f cpu_s=%.6f trials_per_s=%.3f steps_per_s=%.1f\n", event.empty() ? "none" : event.c_str(), last_steps, repeat, total_steps, wall, cpu, repeat / wall, total_steps / wall);
	if(auto ox = dynamic_cast<OxdnaEngine *>(&engine)) {
		printf("trial: seconds_setup=%.6f seconds_steps=%.6f particles=%d\n", ox->backend().seconds_setup, ox->backend().seconds_steps, ox->n_particles());
		if(!out.empty()) ox->write_state(last, out);
	}
	else if(last) {
		printf("trial: state=%s\n", Json::parse("[" + std::to_string((int) (*last)[0]) + "," + std::to_string((int) (*last)[1]) + "]").dump().c_str());
	}
}

}

int main(int argc, char *argv[]) {
	try {
		Logger::init();
		TimingManager::init();
		if(argc < 2) throw oxDNAException("Usage is '%s input_file [flux|stages|committor|report ...] [key=value ...]'", argv[0]);

		input_file inp(true);
		inp.show_overwrite_warnings = false;
		inp.init_from_filename(argv[1]);
		std::string phases;
		getInputString(&inp, "ffs_phases", phases, 0);
		std::vector<std::string> cli_phases;
		for(int a = 2; a < argc; a++) {
			std::string arg = argv[a];
			size_t eq = arg.find('=');
			if(eq == std::string::npos) cli_phases.push_back(arg);
			else inp.set_value(trimmed(arg.substr(0, eq)), trimmed(arg.substr(eq + 1)));
		}
		std::vector<std::string> run_phases;
		if(!cli_phases.empty()) run_phases = cli_phases;
		else {
			if(phases.empty()) phases = "flux,stages,report";
			for(auto &p : Utils::split(phases, ',')) run_phases.push_back(trimmed(p));
		}
		for(auto &p : run_phases) {
			if(p != "flux" && p != "stages" && p != "committor" && p != "report" && p != "trial") throw oxDNAException("Unknown phase '%s' (flux, stages, committor, report, trial)", p.c_str());
		}

		// relative paths in the input file are relative to its directory
		std::string in_path = argv[1];
		size_t slash = in_path.rfind('/');
		if(slash != std::string::npos) {
			if(chdir(in_path.substr(0, slash).c_str()) != 0) throw oxDNAException("Cannot change to the directory of the input file");
		}

		DriverConfig cfg = read_driver_config(inp);
		make_parent_dirs(cfg.workdir + "/x");
		cfg.workdir = absolute_path(cfg.workdir);

		std::shared_ptr<Engine> engine;
		Json start;
		if(cfg.engine == "toy") {
			ToyParameters tp = read_toy(inp);
			cfg.n_interfaces = (int) tp.levels.size();
			engine = std::make_shared<ToyEngine>(tp);
			start = Json::array();
			std::string st = Utils::sformat("%d,0", tp.xA - 2);
			getInputString(&inp, "ffs_toy_start", st, 0);
			auto v = Utils::split(st, ',');
			if(v.size() != 2) throw oxDNAException("ffs_toy_start must be 'x,y'");
			start.push_back(Json(atoi(v[0].c_str())));
			start.push_back(Json(atoi(v[1].c_str())));
		}
		else {
			std::map<std::string, std::string> conds;
			std::string text;
			for(auto &kv : inp.keys) {
				if(kv.first.compare(0, 9, "ffs_cond_") == 0) {
					getInputString(&inp, kv.first.c_str(), text, 1);
					conds[kv.first.substr(9)] = text;
				}
			}
			if(!conds.count("A")) throw oxDNAException("ffs_cond_A is missing");
			int n = 0;
			while(conds.count("L" + std::to_string(n))) n++;
			cfg.n_interfaces = n;

			input_file einp;
			einp.show_overwrite_warnings = false;
			for(auto &kv : inp.keys) {
				if(!dropped_for_engine(kv.first)) {
					std::string v;
					getInputString(&inp, kv.first.c_str(), v, 0);
					einp.set_value(kv.first, v);
				}
			}
			std::string conf;
			getInputString(&inp, "conf_file", conf, 1);
			start = Json(absolute_path(conf));
			std::string no_cond = cfg.workdir + "/no_conditions.txt";
			{
				std::ofstream f(no_cond);
				f << "# the FFS driver evaluates the stop conditions itself; the backend gets none\n";
			}
			einp.set_value("sim_type", "FFS_MD");
			einp.set_value("backend", "CPU");
			einp.set_value("steps", "1");
			einp.set_value("ffs_file", no_cond);
			einp.set_value("lastconf_file", "/dev/null");
			einp.set_value("trajectory_file", "/dev/null");
			einp.set_value("energy_file", "/dev/null");
			einp.set_value("print_conf_interval", "1e18");
			einp.set_value("print_energy_every", "1e18");
			einp.set_value("no_stdout_energy", "1");
			einp.set_value("refresh_vel", "1");
			einp.set_value("restart_step_counter", "1");
			einp.set_value("time_scale", "linear");
			OxdnaEngineOptions opt;
			opt.store = cfg.workdir + "/store";
			std::string mode = "inproc";
			getInputString(&inp, "ffs_engine_mode", mode, 0);
			if(mode != "inproc" && mode != "fork") throw oxDNAException("ffs_engine_mode must be 'inproc' or 'fork'");
			opt.fork_per_run = mode == "fork";
			int cache_mb = 512;
			getInputInt(&inp, "ffs_cache_mb", &cache_mb, 0);
			opt.cache_bytes = (size_t) cache_mb << 20;
			engine = std::make_shared<OxdnaEngine>(einp, conds, opt);
			bool fast = true;
			getInputBool(&inp, "ffs_fast_step", &fast, 0);
			static_cast<OxdnaEngine *>(engine.get())->backend().use_fast_step = fast;
			// warnings of the backend (large displacements) would be printed once per trial
			Logger::instance()->disable_log("ffs");
		}

		// the "trial" diagnostic phase is run before the driver exists, so that it works without ffs_stage_trials
		for(auto &p : run_phases) {
			if(p == "trial") run_trial_phase(inp, *engine, start, cfg);
		}

		Driver driver(cfg, *engine, start);
		for(auto &p : run_phases) {
			if(p == "trial") continue;
			if(p == "flux") driver.phase_flux();
			else if(p == "stages") driver.phase_stages();
			else if(p == "committor") driver.phase_committor();
			else std::cout << driver.phase_report();
		}
	}
	catch(std::exception &e) {
		fprintf(stderr, "oxDNA_ffs ERROR: %s\n", e.what());
		return 1;
	}
	return 0;
}
