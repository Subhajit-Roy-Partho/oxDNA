/*
 * vmmc_farm.cpp : process farm for native VMMC umbrella runs (no Python at run time).
 *
 * Why: VMMC is single-threaded CPU code, so throughput comes from running many windows/seeds side by side.
 * The farm runs every run of a campaign as a sequence of restartable chunks, keeps at most `workers` oxDNA
 * processes alive, pins each one to its own core (sched_setaffinity, slot k -> k-th entry of `cores`),
 * and renices them (nice 19) so that other users of a shared host keep priority.
 *
 * Directory layout and file names are the same as the Python reference driver (utils/enh_vmmc/vmmc_driver.py), so
 * both analysis tools read the output:  <workdir>/runs/<name>/{op.txt,weights.txt,start.conf,run.json,c000/...}
 * A chunk is complete when c<k>/done exists; re-running the farm resumes at the first incomplete chunk.
 *
 * Sub-commands
 *   vmmc_farm run <campaign>                     run / resume the campaign
 *   vmmc_farm make-op <out> <name> i-j i-j ...   write a 'bond' order-parameter file (pairs of particle indices)
 *   vmmc_farm make-weights <out> <nstates> [<lo> <hi>]   flat weights, zero outside [lo,hi] (hard-wall window)
 *
 * Campaign file (oxDNA style):
 *   oxdna = /path/to/oxDNA        workers = 8         cores = 0-7 (or 0,1,4-7; optional)
 *   chunk_steps = 2000000         print_every = 500   check_every = 5000    print_conf_interval = 500000
 *   base.<oxDNA key> = value      (passed through, e.g. base.interaction_type = RNA2; for data_output_N blocks write
 *                                 the newlines as the two characters backslash-n)
 *   file.topology = top.top       file.op_file = op.txt   file.seq_dep_file = seq.txt   (copied to every run dir)
 *   run = <name> <T> <seed> <start_conf> <weights_file> <side> <nsteps> <equil_steps>
 */
#include <sched.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using std::string;
using std::vector;

[[noreturn]] static void die(const string &m) {
	std::cerr << "vmmc_farm: " << m << std::endl;
	std::exit(1);
}

static string trim(const string &s) {
	size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
	return a == string::npos ? "" : s.substr(a, b - a + 1);
}

static vector<string> split_ws(const string &s) {
	std::istringstream is(s);
	vector<string> o;
	string t;
	while(is >> t) o.push_back(t);
	return o;
}

struct RunSpec {
	string name, T, start, weights, side;
	long seed = 0, nsteps = 0, equil = 0;
};

struct Campaign {
	string oxdna, workdir = ".";
	int workers = 1;
	vector<int> cores;
	long chunk_steps = 2000000, print_every = 500, check_every = 5000, print_conf_interval = 500000;
	std::map<string, string> base, files;
	vector<RunSpec> runs;
};

static vector<int> parse_cores(const string &v) {
	vector<int> out;
	string s = v;
	for(char &c : s) if(c == ',') c = ' ';
	for(auto &t : split_ws(s)) {
		size_t d = t.find('-');
		if(d == string::npos) out.push_back(std::stoi(t));
		else for(int c = std::stoi(t.substr(0, d)); c <= std::stoi(t.substr(d + 1)); c++) out.push_back(c);
	}
	return out;
}

static Campaign read_campaign(const string &path) {
	std::ifstream f(path);
	if(!f) die("cannot open " + path);
	Campaign c;
	string line;
	int ln = 0;
	while(std::getline(f, line)) {
		++ln;
		size_t h = line.find('#');
		if(h != string::npos) line = line.substr(0, h);
		line = trim(line);
		if(line.empty()) continue;
		size_t eq = line.find('=');
		if(eq == string::npos) die(path + ":" + std::to_string(ln) + ": expected key = value");
		string k = trim(line.substr(0, eq)), v = trim(line.substr(eq + 1));
		if(k == "oxdna") c.oxdna = v;
		else if(k == "workdir") c.workdir = v;
		else if(k == "workers") c.workers = std::stoi(v);
		else if(k == "cores") c.cores = parse_cores(v);
		else if(k == "chunk_steps") c.chunk_steps = std::stol(v);
		else if(k == "print_every") c.print_every = std::stol(v);
		else if(k == "check_every") c.check_every = std::stol(v);
		else if(k == "print_conf_interval") c.print_conf_interval = std::stol(v);
		else if(k.rfind("base.", 0) == 0) c.base[k.substr(5)] = v;
		else if(k.rfind("file.", 0) == 0) c.files[k.substr(5)] = v;
		else if(k == "run") {
			vector<string> t = split_ws(v);
			if(t.size() != 8) die(path + ":" + std::to_string(ln) + ": run = name T seed start weights side nsteps equil");
			RunSpec r;
			r.name = t[0]; r.T = t[1]; r.seed = std::stol(t[2]); r.start = t[3]; r.weights = t[4]; r.side = t[5];
			r.nsteps = std::stol(t[6]); r.equil = std::stol(t[7]);
			c.runs.push_back(r);
		}
		else die(path + ":" + std::to_string(ln) + ": unknown key " + k);
	}
	if(c.oxdna.empty()) die("oxdna = <binary> is required");
	if(!c.files.count("topology") || !c.files.count("op_file")) die("file.topology and file.op_file are required");
	return c;
}

static string rundir(const Campaign &c, const RunSpec &r) { return (fs::path(c.workdir) / "runs" / r.name).string(); }
static string chunkdir(const Campaign &c, const RunSpec &r, int k) {
	char b[16];
	std::snprintf(b, sizeof b, "c%03d", k);
	return (fs::path(rundir(c, r)) / b).string();
}
static int nchunks(const Campaign &c, const RunSpec &r) { return (int) ((r.nsteps + c.chunk_steps - 1) / c.chunk_steps); }

static void setup_run(const Campaign &c, const RunSpec &r) {
	fs::create_directories(rundir(c, r));
	for(auto &kv : c.files) {
		string dst = kv.first == "op_file" ? "op.txt" : fs::path(kv.second).filename().string();
		fs::path d = fs::path(rundir(c, r)) / dst;
		if(!fs::exists(d)) fs::copy_file(kv.second, d);
	}
	fs::path d = fs::path(rundir(c, r)) / "start.conf";
	if(!fs::exists(d)) fs::copy_file(r.start, d);
	d = fs::path(rundir(c, r)) / "weights.txt";
	if(!fs::exists(d)) fs::copy_file(r.weights, d);
	std::ofstream j(fs::path(rundir(c, r)) / "run.json");   // same fields as the Python driver
	j << "{\n \"name\": \"" << r.name << "\",\n \"T\": \"" << r.T << "\",\n \"seed\": " << r.seed << ",\n \"side\": \"" << r.side
	  << "\",\n \"nsteps\": " << r.nsteps << ",\n \"equil_steps\": " << r.equil << "\n}\n";
}

static void write_chunk_input(const Campaign &c, const RunSpec &r, int k) {
	string cd = chunkdir(c, r, k);
	fs::remove_all(cd);
	fs::create_directories(cd);
	std::map<string, string> kv = c.base;
	auto base = [&](const string &p) { return fs::path(p).filename().string(); };
	kv["backend"] = "CPU"; kv["sim_type"] = "VMMC"; kv["ensemble"] = "NVT";
	kv["T"] = r.T; kv["seed"] = std::to_string(r.seed * 1000 + k); kv["steps"] = std::to_string(c.chunk_steps);
	kv["umbrella_sampling"] = "1"; kv["op_file"] = "../op.txt"; kv["weights_file"] = "../weights.txt";
	kv["topology"] = "../" + base(c.files.at("topology"));
	char prev[32];
	std::snprintf(prev, sizeof prev, "../c%03d/last_conf.dat", k - 1);
	kv["conf_file"] = k == 0 ? "../start.conf" : prev;
	kv["lastconf_file"] = "last_conf.dat"; kv["trajectory_file"] = "trajectory.dat";
	kv["print_conf_interval"] = std::to_string(c.print_conf_interval);
	kv["print_energy_every"] = std::to_string(c.print_every);
	kv["energy_file"] = "energy.dat"; kv["no_stdout_energy"] = "1"; kv["restart_step_counter"] = "1";
	kv["last_hist_file"] = "last_hist.dat"; kv["print_traj_hist_file"] = "false";
	kv["equilibration_steps"] = std::to_string(k == 0 ? r.equil : 0);
	kv["time_scale"] = "linear";
	for(auto &f : c.files)
		if(f.first != "topology" && f.first != "op_file" && f.first != "weights_file") kv[f.first] = "../" + base(f.second);
	std::ofstream in(fs::path(cd) / "input");
	for(auto &p : kv) {
		string val = p.second;
		if(p.first.rfind("data_output", 0) == 0)        // allow a block on one line: "{\n name = x \n ... }"
			for(size_t at; (at = val.find("\\n")) != string::npos;) val.replace(at, 2, "\n");
		in << p.first << " = " << val << "\n";
	}
	// from-scratch order-parameter series, an independent check of the incrementally tracked state
	in << "data_output_1 = {\nname = op_series.dat\nprint_every = " << c.check_every << "\ncol_1 = {\ntype = order_parameters\nop_file = ../op.txt\n}\n}\n";
}

struct Job { int run, chunk, slot; pid_t pid; };

static pid_t launch(const Campaign &c, const RunSpec &r, int k, int slot) {
	write_chunk_input(c, r, k);
	string cd = chunkdir(c, r, k);
	pid_t pid = fork();
	if(pid < 0) die("fork failed");
	if(pid == 0) {
		if(!c.cores.empty()) {
			cpu_set_t set;
			CPU_ZERO(&set);
			CPU_SET(c.cores[slot % c.cores.size()], &set);
			sched_setaffinity(0, sizeof set, &set);
		}
		setpriority(PRIO_PROCESS, 0, 19);
		if(chdir(cd.c_str()) != 0) _exit(126);
		FILE *o = freopen("stdout.log", "w", stdout);
		if(dup2(fileno(o), 2) < 0) _exit(126);
		execl(c.oxdna.c_str(), c.oxdna.c_str(), "input", (char *) nullptr);
		_exit(127);
	}
	return pid;
}

static int cmd_run(const string &path) {
	Campaign c = read_campaign(path);
	std::deque<int> ready;                         // runs waiting for their next chunk
	vector<int> next(c.runs.size(), 0);
	for(size_t i = 0; i < c.runs.size(); i++) {
		setup_run(c, c.runs[i]);
		while(next[i] < nchunks(c, c.runs[i]) && fs::exists(fs::path(chunkdir(c, c.runs[i], next[i])) / "done")) next[i]++;
		if(next[i] < nchunks(c, c.runs[i])) ready.push_back((int) i);
	}
	vector<Job> jobs;
	vector<bool> slot_used(c.workers, false);
	int failed = 0;
	while(!ready.empty() || !jobs.empty()) {
		while(!ready.empty() && (int) jobs.size() < c.workers) {
			int ri = ready.front(); ready.pop_front();
			int slot = 0;
			while(slot_used[slot]) slot++;
			slot_used[slot] = true;
			jobs.push_back({ri, next[ri], slot, launch(c, c.runs[ri], next[ri], slot)});
		}
		int status = 0;
		pid_t p = wait(&status);
		if(p < 0) break;
		for(size_t j = 0; j < jobs.size(); j++) {
			if(jobs[j].pid != p) continue;
			Job jb = jobs[j];
			jobs.erase(jobs.begin() + j);
			slot_used[jb.slot] = false;
			const RunSpec &r = c.runs[jb.run];
			string cd = chunkdir(c, r, jb.chunk);
			bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0 && fs::exists(fs::path(cd) / "last_hist.dat") && fs::exists(fs::path(cd) / "last_conf.dat");
			if(!ok) {
				std::ofstream(fs::path(cd) / "FAILED") << "status " << status << "\n";
				std::cerr << "FAILED " << r.name << " chunk " << jb.chunk << std::endl;
				failed++;
				break;
			}
			std::ofstream(fs::path(cd) / "done") << "ok\n";
			if(++next[jb.run] < nchunks(c, r)) ready.push_back(jb.run);
			else std::cout << "finished " << r.name << std::endl;
			break;
		}
	}
	return failed ? 1 : 0;
}

static int cmd_make_op(int argc, char **argv) {
	if(argc < 5) die("make-op <out> <name> i-j [i-j ...]");
	std::ofstream o(argv[2]);
	o << "{\norder_parameter = bond\nname = " << argv[3] << "\n";
	for(int i = 4; i < argc; i++) {
		string t = argv[i];
		size_t d = t.find('-');
		if(d == string::npos) die("pair must look like i-j: " + t);
		o << "pair" << (i - 3) << " = " << t.substr(0, d) << ", " << t.substr(d + 1) << "\n";
	}
	o << "}\n";
	return 0;
}

static int cmd_make_weights(int argc, char **argv) {
	if(argc != 4 && argc != 6) die("make-weights <out> <nstates> [<lo> <hi>]");
	int n = std::stoi(argv[3]), lo = 0, hi = n - 1;
	if(argc == 6) { lo = std::stoi(argv[4]); hi = std::stoi(argv[5]); }
	std::ofstream o(argv[2]);
	for(int s = 0; s < n; s++) o << s << " " << (s >= lo && s <= hi ? "1.0" : "0.0") << "\n";
	return 0;
}

int main(int argc, char **argv) {
	if(argc < 3) die("usage: vmmc_farm run <campaign> | make-op ... | make-weights ...");
	string c = argv[1];
	if(c == "run") return cmd_run(argv[2]);
	if(c == "make-op") return cmd_make_op(argc, argv);
	if(c == "make-weights") return cmd_make_weights(argc, argv);
	die("unknown sub-command " + c);
}
