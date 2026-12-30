/**
 * @file    FFSDriver.cpp
 */
#include "FFSDriver.h"
#include "FFSFarm.h"
#include "FFSStats.h"

#include "../Utilities/Utils.h"
#include "../Utilities/oxDNAException.h"
#include "../Utilities/parse_input/parse_input.h"

#include <cmath>
#include <cstdarg>
#include <ctime>
#include <set>
#include <fcntl.h>
#include <unistd.h>

namespace oxffs {

namespace {

const double NaN = std::nan("");

std::vector<long long> parse_int_list(const std::string &s, const char *key) {
	std::vector<long long> out;
	for(auto &tok : Utils::split(s, ',')) {
		std::string t = trimmed(tok);
		if(t.empty()) continue;
		char *end = nullptr;
		double v = strtod(t.c_str(), &end);
		if(*end != '\0') throw oxDNAException("Key '%s': '%s' is not a number", key, t.c_str());
		out.push_back((long long) v);
	}
	return out;
}

long long get_steps(input_file &inp, const char *key, long long def, int mandatory) {
	std::string v;
	if(getInputString(&inp, key, v, mandatory) != KEY_FOUND) return def;
	char *end = nullptr;
	double d = strtod(v.c_str(), &end);
	if(*end != '\0' || d < 0) throw oxDNAException("Key '%s': '%s' is not a non-negative number", key, v.c_str());
	return (long long) d;
}

std::string fmt(double x, int nd = 4) {
	if(!std::isfinite(x)) return "n/a";
	return Utils::sformat("%.*g", nd, x);
}

double num(const Json &j) {
	return j.is_null() ? NaN : j.as_double();
}

}

DriverConfig read_driver_config(input_file &inp) {
	DriverConfig c;
	getInputString(&inp, "ffs_engine", c.engine, 1);
	if(c.engine != "toy" && c.engine != "oxdna") throw oxDNAException("ffs_engine must be 'toy' or 'oxdna', not '%s'", c.engine.c_str());
	getInputString(&inp, "ffs_workdir", c.workdir, 1);
	int seed = 1;
	getInputInt(&inp, "ffs_seed", &seed, 1);
	c.seed = seed;
	getInputInt(&inp, "ffs_replicas", &c.replicas, 1);
	getInputInt(&inp, "ffs_walkers", &c.walkers, 0);
	getInputInt(&inp, "ffs_workers", &c.workers, 0);
	getInputBool(&inp, "ffs_fsync", &c.do_fsync, 0);
	if(c.replicas < 1 || c.walkers < 1) throw oxDNAException("ffs_replicas and ffs_walkers must be >= 1");
	std::string rl;
	if(getInputString(&inp, "ffs_replica_list", rl, 0) == KEY_FOUND) {
		for(auto v : parse_int_list(rl, "ffs_replica_list")) {
			if(v < 0 || v >= c.replicas) throw oxDNAException("ffs_replica_list: replica %lld is outside 0..%d", v, c.replicas - 1);
			c.replica_list.push_back((int) v);
		}
	}
	else {
		for(int r = 0; r < c.replicas; r++) c.replica_list.push_back(r);
	}
	double mw = 0.;
	getInputNumber(&inp, "ffs_max_wall_s", &mw, 0);
	c.max_wall_s = mw;

	std::string mode = "continuing";
	getInputString(&inp, "ffs_flux_mode", mode, 0);
	if(mode != "continuing" && mode != "restart") throw oxDNAException("ffs_flux_mode must be 'continuing' or 'restart'");
	c.restart_flux = mode == "restart";
	c.flux.n_cycles = get_steps(inp, "ffs_flux_cycles", 100, 1);
	c.flux.warmup_steps = get_steps(inp, "ffs_flux_warmup_steps", 0, 0);
	c.flux.leg_steps = get_steps(inp, "ffs_flux_leg_steps", 1000000000LL, 0);
	c.flux.max_total_steps = get_steps(inp, "ffs_flux_max_total_steps", 1000000000000LL, 0);
	getInputString(&inp, "ffs_back_target", c.flux.back_target, 0);

	std::string tr;
	getInputString(&inp, "ffs_stage_trials", tr, 1);
	c.trials = parse_int_list(tr, "ffs_stage_trials");
	c.stage_max_steps = get_steps(inp, "ffs_stage_max_steps", 1000000000LL, 0);
	getInputInt(&inp, "ffs_only_stage", &c.only_stage, 0);
	getInputBool(&inp, "ffs_refresh_velocities", &c.stage_refresh_velocities, 0);

	if(getInputInt(&inp, "ffs_committor_interface", &c.committor_interface, 0) == KEY_FOUND) {
		c.committor_confs = get_steps(inp, "ffs_committor_confs", 0, 1);
		c.committor_shots = get_steps(inp, "ffs_committor_shots", 0, 1);
		c.committor_max_steps = get_steps(inp, "ffs_committor_max_steps", 1000000000LL, 0);
	}
	getInputInt(&inp, "ffs_bootstrap", &c.n_boot, 0);
	getInputInt(&inp, "ffs_mc_samples", &c.n_mc, 0);
	return c;
}

Driver::Driver(const DriverConfig &cfg, Engine &engine, const Json &start) :
				_cfg(cfg),
				_engine(engine),
				_ladder(cfg.n_interfaces),
				_start(start) {
	make_parent_dirs(_cfg.workdir + "/x");
	_logfile.open(_cfg.workdir + "/ffs.log", std::ios::app);
	if((int) _cfg.trials.size() < _ladder.n_stages()) {
		throw oxDNAException("ffs_stage_trials lists %zu numbers but there are %d stages (interfaces L0..L%d)", _cfg.trials.size(), _ladder.n_stages(), cfg.n_interfaces - 1);
	}
}

void Driver::_log(const char *fmt_str, ...) {
	char buf[1024];
	va_list ap;
	va_start(ap, fmt_str);
	vsnprintf(buf, sizeof(buf), fmt_str, ap);
	va_end(ap);
	time_t now = time(nullptr);
	char ts[32];
	strftime(ts, sizeof(ts), "%F %T", localtime(&now));
	_logfile << ts << " " << buf << std::endl;
}

double Driver::_deadline() const {
	return _cfg.max_wall_s > 0. ? wall_seconds() + _cfg.max_wall_s : 0.;
}

void Driver::_record(const std::string &file, const Json &rec) {
	if(file == WARNING_FILE) {
		_warnings.push_back(rec.get("msg").as_string());
		_log("WARNING: %s", _warnings.back().c_str());
		fprintf(stderr, "oxDNA_ffs WARNING: %s\n", _warnings.back().c_str());
		return;
	}
	append_jsonl(_cfg.workdir + "/" + file, rec, false);
	_records_seen++;
	if(_cfg.do_fsync) {
		_dirty.insert(file);
		_sync_files(false);
	}
}

// A synchronous write per record would make the coordinator, which is the only writer, the bottleneck on network file
// systems (fsync can take a second). A killed process cannot lose records that are in the kernel's page cache; only a crash of
// the machine can, and the lost trials are simply redone.
void Driver::_sync_files(bool force) {
	double now = wall_seconds();
	if(_dirty.empty() || (!force && now - _last_sync < 1.0)) return;
	for(auto &f : _dirty) {
		int fd = open((_cfg.workdir + "/" + f).c_str(), O_RDONLY);
		if(fd >= 0) {
			fsync(fd);
			close(fd);
		}
	}
	_dirty.clear();
	_last_sync = now;
}

std::vector<std::vector<Json> > Driver::_flux_records(int rep) {
	std::vector<std::vector<Json> > out;
	for(int w = 0; w < _cfg.walkers; w++) out.push_back(read_jsonl(_cfg.workdir + "/" + flux_file(rep, w)));
	return out;
}

std::vector<Json> Driver::_pool(int rep, int interface) {
	if(interface == 0) return flux_pool(_flux_records(rep));
	return stage_pool(read_jsonl(_cfg.workdir + "/" + stage_file(rep, interface - 1)));
}

void Driver::phase_flux() {
	std::vector<std::pair<int, int> > tasks;
	for(int r : _cfg.replica_list) {
		for(int w = 0; w < _cfg.walkers; w++) tasks.push_back( { r, w });
	}
	_log("flux phase (%s): %zu replicas x %d walkers, %lld cycles per walker, %d workers", _cfg.restart_flux ? "restart" : "continuing", _cfg.replica_list.size(), _cfg.walkers, _cfg.flux.n_cycles, _cfg.workers);
	FluxParameters fp = _cfg.flux;
	fp.deadline = _deadline();
	size_t before = _records_seen;
	_warnings.clear();
	Farm::run(_cfg.workers, tasks.size(), [&](size_t t, RecordSink &sink) {
		try {
			if(_cfg.restart_flux) run_flux_restart(_engine, _ladder, _start, tasks[t].first, tasks[t].second, fp, _cfg.workdir, _cfg.seed, sink);
			else run_flux_walker(_engine, _ladder, _start, tasks[t].first, tasks[t].second, fp, _cfg.workdir, _cfg.seed, sink);
		}
		catch(StallError &e) {
			// a walker whose start configuration did not reach A is dropped and the others go on (as in run_ffs.py)
			Json w = Json::object();
			w["msg"] = Json(Utils::sformat("replica %d walker %d dropped: %s", tasks[t].first, tasks[t].second, e.what()));
			sink.emit(WARNING_FILE, w);
		}
	}, [&](const std::string &file, const Json &rec) {
		_record(file, rec);
	}, fp.deadline);
	_sync_files(true);
	if(!tasks.empty() && _warnings.size() >= tasks.size()) {
		throw oxDNAException("every flux walker was refused: %s", _warnings[0].c_str());
	}
	_log("flux phase done (%zu new records)", _records_seen - before);
}

void Driver::phase_stages() {
	double deadline = _deadline();
	for(int i = 0; i < _ladder.n_stages(); i++) {
		if(_cfg.only_stage >= 0 && i != _cfg.only_stage) continue;
		std::vector<std::vector<Json> > pools(_cfg.replicas);
		struct Task {
			int rep, t;
		};
		std::vector<Task> tasks;
		for(int r : _cfg.replica_list) {
			pools[r] = _pool(r, i);
			if(pools[r].empty()) {
				_log("stage %d replica %d: empty pool, skipped", i, r);
				continue;
			}
			std::set<long long> done;
			for(auto &rec : read_jsonl(_cfg.workdir + "/" + stage_file(r, i))) done.insert(rec.get("t").as_int());
			for(long long t = 0; t < _cfg.trials[i]; t++) {
				if(!done.count(t)) tasks.push_back( { r, (int) t });
			}
			_log("stage %d replica %d: pool %zu, trials %lld, %lld already done", i, r, pools[r].size(), _cfg.trials[i], (long long) done.size());
		}
		size_t started = Farm::run(_cfg.workers, tasks.size(), [&](size_t k, RecordSink &sink) {
			run_stage_trial(_engine, _ladder, i, pools[tasks[k].rep], tasks[k].rep, tasks[k].t, _cfg.seed, _cfg.stage_max_steps, sink, _cfg.stage_refresh_velocities);
		}, [&](const std::string &file, const Json &rec) {
			_record(file, rec);
		}, deadline);
		_sync_files(true);
		_log("stage %d: %zu of %zu trials run", i, started, tasks.size());
		if(deadline > 0. && wall_seconds() > deadline) {
			_log("deadline reached");
			return;
		}
	}
	_log("stages phase done");
}

void Driver::phase_committor() {
	if(_cfg.committor_interface < 0) throw oxDNAException("The committor phase needs ffs_committor_interface, ffs_committor_confs and ffs_committor_shots");
	int i = _cfg.committor_interface;
	if(i >= _ladder.n_stages()) throw oxDNAException("ffs_committor_interface = %d: the last interface is the final state", i);
	std::vector<Json> pool;
	for(int r : _cfg.replica_list) {
		auto p = _pool(r, i);
		pool.insert(pool.end(), p.begin(), p.end());
	}
	if(pool.empty()) throw oxDNAException("The pool of interface L%d is empty: run the flux and stage phases first", i);
	std::string file = committor_file(i);
	std::set<std::pair<long long, long long> > done;
	for(auto &rec : read_jsonl(_cfg.workdir + "/" + file)) done.insert( { rec.get("c").as_int(), rec.get("shot").as_int() });
	std::vector<std::pair<size_t, int> > tasks;
	for(size_t c : committor_selection(pool.size(), (size_t) _cfg.committor_confs, _cfg.seed)) {
		for(int s = 0; s < _cfg.committor_shots; s++) {
			if(!done.count( { (long long) c, s })) tasks.push_back( { c, s });
		}
	}
	_log("committor at L%d: pool %zu, %zu shots to run", i, pool.size(), tasks.size());
	Farm::run(_cfg.workers, tasks.size(), [&](size_t k, RecordSink &sink) {
		run_committor_shot(_engine, _ladder, pool, i, tasks[k].first, tasks[k].second, _cfg.seed, _cfg.committor_max_steps, sink);
	}, [&](const std::string &f, const Json &rec) {
		_record(f, rec);
	}, _deadline());
	_sync_files(true);
	_log("committor phase done");
}

std::string Driver::phase_report() {
	const int R = _cfg.replicas;
	Json out = Json::object();
	Json reps = Json::array();
	std::vector<double> rates, fl_per;
	long long tot_steps = 0;
	double tot_cpu = 0.;
	struct Stage {
		Json est;
	};
	std::vector<std::vector<Json> > stage_est(R);
	std::vector<Json> flux_est(R);
	long long last_succ = 0;
	for(int r = 0; r < R; r++) {
		auto fr = _flux_records(r);
		Json fe = flux_estimate(fr);
		flux_est[r] = fe;
		std::vector<double> Ps, ses;
		Json stages = Json::array();
		for(int i = 0; i < _ladder.n_stages(); i++) {
			auto tr = stage_trials_planned(read_jsonl(_cfg.workdir + "/" + stage_file(r, i)), _cfg.trials[i]);
			auto pool = _pool(r, i);
			Json est;
			if(!tr.empty()) est = stage_estimate(tr, std::max<size_t>(pool.size(), 1), _cfg.n_boot, (unsigned long long) r);
			else {
				est = Json::object();
				est["P"] = Json(NaN);
				est["n_trials"] = Json(0);
			}
			Ps.push_back(num(est.get("P")));
			ses.push_back(est.has("se_boot") ? num(est.get("se_boot")) : NaN);
			stages.push_back(est);
			stage_est[r].push_back(est);
		}
		double flux = fe.has("flux") ? num(fe.get("flux")) : NaN;
		double fse = fe.has("se_renewal") ? num(fe.get("se_renewal")) : NaN;
		auto rate = rate_from_parts(flux, Ps, fse, ses);
		long long steps = fe.has("T_steps") ? fe.get("T_steps").as_int() : 0;
		double cpu = fe.has("cpu_s") ? num(fe.get("cpu_s")) : 0.;
		for(auto &s : stage_est[r]) {
			if(s.has("steps")) steps += s.get("steps").as_int();
			if(s.has("cpu_s")) cpu += num(s.get("cpu_s"));
		}
		tot_steps += steps;
		tot_cpu += cpu;
		rates.push_back(rate.first);
		fl_per.push_back(flux);
		Json ro = Json::object();
		ro["replica"] = Json(r);
		ro["flux"] = fe;
		ro["stages"] = stages;
		ro["rate"] = Json(rate.first);
		ro["rate_se_propagated"] = Json(rate.second);
		ro["steps"] = Json(steps);
		ro["cpu_s"] = Json(cpu);
		reps.push_back(ro);
		if(_ladder.n_stages() > 0 && stage_est[r].back().has("n_success")) last_succ += stage_est[r].back().get("n_success").as_int();
	}
	out["replicas"] = reps;
	Json comb = combine_replicas(rates);
	out["combined_replicas"] = comb;

	Json pooled = Json::object();
	long long N = 0, T = 0;
	for(int r = 0; r < R; r++) {
		if(flux_est[r].has("n_cross")) N += flux_est[r].get("n_cross").as_int();
		if(flux_est[r].has("T_steps")) T += flux_est[r].get("T_steps").as_int();
	}
	double pflux = T ? (double) N / T : NaN;
	pooled["flux"] = Json(pflux);
	Json pst = Json::array();
	std::vector<double> Ps, ses;
	for(int i = 0; i < _ladder.n_stages(); i++) {
		long long n = 0, s = 0;
		double sumsq = 0.;
		bool all_finite = true;
		for(int r = 0; r < R; r++) {
			auto &e = stage_est[r][i];
			if(e.has("n_trials")) n += e.get("n_trials").as_int();
			if(e.has("n_success")) s += e.get("n_success").as_int();
			double se = e.has("se_boot") ? num(e.get("se_boot")) : NaN;
			if(!std::isfinite(se)) all_finite = false;
			else sumsq += se * se;
		}
		double P = n ? (double) s / n : NaN;
		double se = all_finite ? std::sqrt(sumsq) / R : NaN;
		Json o = Json::object();
		o["n_trials"] = Json(n);
		o["n_success"] = Json(s);
		o["P"] = Json(P);
		o["se_boot"] = Json(se);
		o["se_binom"] = Json(n ? std::sqrt(P * (1 - P) / n) : NaN);
		pst.push_back(o);
		Ps.push_back(P);
		ses.push_back(se);
	}
	pooled["stages"] = pst;
	double fse_rep = NaN;
	if(R >= 2) {
		double m = 0.;
		for(double f : fl_per) m += f;
		m /= R;
		double ss = 0.;
		for(double f : fl_per) ss += (f - m) * (f - m);
		fse_rep = std::sqrt(ss / (R - 1)) / std::sqrt((double) R);
	}
	pooled["flux_se_replicas"] = Json(fse_rep);
	auto prate = rate_from_parts(pflux, Ps, fse_rep, ses);
	pooled["rate"] = Json(prate.first);
	pooled["rate_se_propagated"] = Json(prate.second);
	out["pooled"] = pooled;
	out["total_steps"] = Json(tot_steps);
	out["total_cpu_s"] = Json(tot_cpu);
	out["final_stage_successes"] = Json(last_succ);
	out["cost_steps_per_final_crossing"] = Json(last_succ ? (double) tot_steps / last_succ : NaN);
	out["cost_cpu_s_per_final_crossing"] = Json(last_succ ? tot_cpu / last_succ : NaN);
	std::vector<std::pair<std::string, Json> > committors;
	for(int i = 0; i < _ladder.n_stages(); i++) {
		auto shots = read_jsonl(_cfg.workdir + "/" + committor_file(i));
		if(!shots.empty()) {
			std::string name = Utils::sformat("committor_L%d", i);
			Json c = committor_analysis(shots, _cfg.n_mc, 0, 50);
			out[name] = c;
			committors.push_back( { name, c });
		}
	}

	std::string txt = Utils::sformat("run %s: %d replicas x %d walkers\n\n", _cfg.workdir.c_str(), R, _cfg.walkers);
	std::string line = "flux per replica (per step): ";
	std::string cr = "  (crossings: ";
	for(int r = 0; r < R; r++) {
		line += (r ? ", " : "") + fmt(fl_per[r]);
		cr += (r ? ", " : "") + (flux_est[r].has("n_cross") ? std::to_string(flux_est[r].get("n_cross").as_int()) : std::string("0"));
	}
	txt += line + cr + ")\n";
	txt += Utils::sformat("pooled flux %s +- %s (replica spread)\n", fmt(pflux).c_str(), fmt(fse_rep).c_str());
	for(int i = 0; i < _ladder.n_stages(); i++) {
		auto &s = pst[i];
		txt += Utils::sformat("P(L%d->L%d) = %s +- %s (boot), binomial %s, %lld/%lld\n", i, i + 1, fmt(num(s.get("P"))).c_str(), fmt(num(s.get("se_boot"))).c_str(), fmt(num(s.get("se_binom"))).c_str(), s.get("n_success").as_int(), s.get("n_trials").as_int());
	}
	txt += Utils::sformat("rate pooled %s +- %s (propagated)\n", fmt(prate.first).c_str(), fmt(prate.second).c_str());
	std::string rr = "rate per replica: ";
	for(int r = 0; r < R; r++) rr += (r ? ", " : "") + fmt(rates[r]);
	txt += rr + "\n";
	if(comb.has("mean")) {
		txt += Utils::sformat("rate replica mean %s +- %s (se of %lld replicas), geometric mean %s, rel spread %s\n", fmt(num(comb.get("mean"))).c_str(), fmt(num(comb.get("se"))).c_str(), comb.get("n_rep").as_int(), fmt(num(comb.get("geo_mean"))).c_str(), fmt(num(comb.get("rel_spread"))).c_str());
	}
	txt += Utils::sformat("cost: %.3g steps total, %.3g cpu-s, %s steps per final-state crossing\n", (double) tot_steps, tot_cpu, fmt(num(out.get("cost_steps_per_final_crossing"))).c_str());
	for(auto &c : committors) {
		txt += Utils::sformat("%s: %s (p_mean %s, p-value %s, %lld confs)\n", c.first.c_str(), c.second.get("verdict").as_string().c_str(), fmt(num(c.second.get("p_mean"))).c_str(), fmt(num(c.second.get("p_value"))).c_str(), c.second.get("n_confs").as_int());
	}
	std::ofstream rj(_cfg.workdir + "/report.json");
	rj << out.dump(1) << "\n";
	std::ofstream rt(_cfg.workdir + "/report.txt");
	rt << txt;
	return txt;
}

}
