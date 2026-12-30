/**
 * @file    FFSAlgorithms.cpp
 */
#include "FFSAlgorithms.h"
#include "../Utilities/Utils.h"

#include <algorithm>
#include <cstdio>

namespace oxffs {

std::string flux_file(int rep, int walker) {
	return Utils::sformat("flux_r%d_w%d.jsonl", rep, walker);
}

std::string stage_file(int rep, int stage) {
	return Utils::sformat("stage_r%d_s%d.jsonl", rep, stage);
}

std::string committor_file(int interface) {
	return Utils::sformat("committor_L%d.jsonl", interface);
}

namespace {

Json cycle_record(long long k, long long t_f, long long t_b, const Json &cross, const Json &cont, bool b_hit, double cpu) {
	Json r = Json::object();
	r["type"] = Json("cycle");
	r["k"] = Json(k);
	r["t_f"] = Json(t_f);
	r["t_b"] = Json(t_b);
	r["cross"] = cross;
	r["cont"] = cont;
	r["b_hit"] = Json(b_hit);
	r["cpu"] = Json(cpu);
	return r;
}

bool is_cycle(const Json &r) {
	return r.get("type").is_string() && r.get("type").as_string() == "cycle";
}

bool is_start(const Json &r) {
	return r.get("type").is_string() && r.get("type").as_string() == "start";
}

}

std::vector<Json> run_flux_walker(Engine &engine, const Ladder &ladder, const Json &start, int rep, int walker, const FluxParameters &fp, const std::string &workdir, long long seed0, RecordSink &sink) {
	std::string back_target = fp.back_target.empty() ? ladder.A : fp.back_target;
	std::string fname = flux_file(rep, walker);
	std::vector<Json> recs = read_jsonl(workdir + "/" + fname);
	std::vector<const Json *> cycles, starts;
	for(auto &r : recs) {
		if(is_cycle(r)) cycles.push_back(&r);
		else if(is_start(r)) starts.push_back(&r);
	}
	const std::string L0 = ladder.names[0];
	const std::string key = Utils::sformat("rep%d/flux_w%d", rep, walker);
	auto emit = [&](const Json &rec) {
		sink.emit(fname, rec);
		recs.push_back(rec);
	};

	Json cont;
	if(starts.empty()) {
		State s0 = engine.load(start);
		RunResult r0 = engine.run(s0, { }, make_seed( { seed0, rep, walker, 1, 0 }), fp.warmup_steps, true);
		RunResult r = engine.run(r0.state, { ladder.A }, make_seed( { seed0, rep, walker, 1, 1 }), fp.leg_steps, true);
		if(r.event != ladder.A) {
			throw StallError(Utils::sformat("walker %d/%d: could not reach A after warm-up (start configuration not in A?)", rep, walker));
		}
		cont = engine.persist(r.state, key + "_cont_init");
		Json rec = Json::object();
		rec["type"] = Json("start");
		rec["cont"] = cont;
		rec["warmup_steps"] = Json(fp.warmup_steps);
		emit(rec);
	}
	else {
		cont = cycles.empty() ? starts[0]->get("cont") : cycles.back()->get("cont");
	}
	long long k = (long long) cycles.size();
	long long total = 0;
	for(auto c : cycles) total += c->get("t_f").as_int() + c->get("t_b").as_int();

	while(k < fp.n_cycles && total < fp.max_total_steps) {
		if(fp.deadline > 0. && wall_seconds() > fp.deadline) break;
		long long t_f = 0;
		double cpu = 0.;
		State state = engine.load(cont);
		int leg = 0;
		RunResult r;
		while(true) {
			long long budget = std::max(1LL, std::min(fp.leg_steps, fp.max_total_steps - total - t_f));
			r = engine.run(state, { L0 }, make_seed( { seed0, rep, walker, 2, k, leg }), budget, false);
			t_f += r.steps;
			cpu += r.cpu_s;
			leg++;
			state = r.state;
			if(r.event == L0) break;
			if(total + t_f >= fp.max_total_steps) break;
		}
		if(r.event != L0) {
			// budget exhausted without a crossing: the time counts, then the walker stops
			Json rec = Json::object();
			rec["type"] = Json("tail");
			rec["t_f"] = Json(t_f);
			rec["cpu"] = Json(cpu);
			emit(rec);
			total += t_f;
			break;
		}
		Json cross = engine.persist(r.state, Utils::sformat("%s_cross_%lld", key.c_str(), k));
		long long t_b = 0;
		bool b_hit = false;
		leg = 0;
		RunResult r2;
		while(true) {
			long long budget = std::max(1LL, std::min(fp.leg_steps, fp.max_total_steps - total - t_f - t_b));
			r2 = engine.run(state, { back_target, ladder.B() }, make_seed( { seed0, rep, walker, 2, k, 1000 + leg }), budget, false);
			t_b += r2.steps;
			cpu += r2.cpu_s;
			leg++;
			state = r2.state;
			if(r2.event == back_target) break;
			if(r2.event == ladder.B()) {
				b_hit = true;
				break;
			}
			if(total + t_f + t_b >= fp.max_total_steps) break;
		}
		if(r2.event.empty()) {
			Json rec = cycle_record(k, t_f, t_b, cross, cont, false, cpu);
			rec["incomplete"] = Json(true);
			emit(rec);
			total += t_f + t_b;
			k++;
			break;
		}
		if(!b_hit) cont = engine.persist(r2.state, Utils::sformat("%s_cont_%lld", key.c_str(), k));
		Json rec = cycle_record(k, t_f, t_b, cross, cont, b_hit, cpu);
		if(back_target != ladder.A) rec["note"] = Json("back leg ends at " + back_target + ", not A (wrong-rule negative control)");
		emit(rec);
		total += t_f + t_b;
		k++;
	}
	return recs;
}

std::vector<Json> run_flux_restart(Engine &engine, const Ladder &ladder, const Json &start, int rep, int walker, const FluxParameters &fp, const std::string &workdir, long long seed0, RecordSink &sink) {
	std::string fname = flux_file(rep, walker);
	std::vector<Json> recs = read_jsonl(workdir + "/" + fname);
	long long k = 0, total = 0;
	for(auto &r : recs) {
		if(is_cycle(r)) {
			k++;
			total += r.get("t_f").as_int();
		}
	}
	const std::string key = Utils::sformat("rep%d/flux_w%d", rep, walker);
	auto emit = [&](const Json &rec) {
		sink.emit(fname, rec);
		recs.push_back(rec);
	};
	State s0 = engine.load(start);
	if(recs.empty()) {
		RunResult r = engine.run(s0, { ladder.A }, make_seed( { seed0, rep, walker, 4, 0 }), 1, true);
		if(r.event != ladder.A) throw StallError("restart flux: the start configuration is not in A");
		Json rec = Json::object();
		rec["type"] = Json("start");
		rec["mode"] = Json("restart");
		emit(rec);
	}
	const std::string L0 = ladder.names[0];
	while(k < fp.n_cycles && total < fp.max_total_steps) {
		if(fp.deadline > 0. && wall_seconds() > fp.deadline) break;
		long long t_f = 0;
		double cpu = 0.;
		int leg = 0;
		State state = s0;
		RunResult r;
		while(true) {
			long long budget = std::max(1LL, std::min(fp.leg_steps, fp.max_total_steps - total - t_f));
			r = engine.run(state, { L0 }, make_seed( { seed0, rep, walker, 3, k, leg }), budget, leg == 0);
			t_f += r.steps;
			cpu += r.cpu_s;
			leg++;
			state = r.state;
			if(r.event == L0 || total + t_f >= fp.max_total_steps) break;
		}
		if(r.event != L0) {
			Json rec = Json::object();
			rec["type"] = Json("tail");
			rec["t_f"] = Json(t_f);
			rec["cpu"] = Json(cpu);
			emit(rec);
			break;
		}
		Json cross = engine.persist(r.state, Utils::sformat("%s_cross_%lld", key.c_str(), k));
		Json rec = cycle_record(k, t_f, 0, cross, Json(), false, cpu);
		rec["mode"] = Json("restart");
		emit(rec);
		total += t_f;
		k++;
	}
	return recs;
}

Json run_stage_trial(Engine &engine, const Ladder &ladder, int stage, const std::vector<Json> &pool, int rep, int trial, long long seed0, long long max_steps, RecordSink &sink, bool refresh_velocities) {
	Rng pick(make_seed( { seed0, rep, stage, trial, 77 }));
	size_t c = pick.below(pool.size());
	const std::string &target = ladder.names[stage + 1];
	State start = engine.load(pool[c]);
	RunResult r = engine.run(start, { target, ladder.A }, make_seed( { seed0, rep, stage, trial, 5 }), max_steps, refresh_velocities);
	Json rec = Json::object();
	rec["t"] = Json(trial);
	rec["c"] = Json((long long) c);
	Json handle;
	if(r.event == target) {
		rec["outcome"] = Json("success");
		handle = engine.persist(r.state, Utils::sformat("rep%d/stage%d_succ_%d", rep, stage, trial));
	}
	else if(r.event == ladder.A) rec["outcome"] = Json("fail");
	else rec["outcome"] = Json("timeout");
	rec["steps"] = Json(r.steps);
	rec["cpu"] = Json(r.cpu_s);
	rec["handle"] = handle;
	sink.emit(stage_file(rep, stage), rec);
	return rec;
}

std::vector<size_t> committor_selection(size_t pool_size, size_t n_confs, long long seed0) {
	Rng rng(make_seed( { seed0, 999, 1 }));
	std::vector<size_t> idx(pool_size);
	for(size_t i = 0; i < pool_size; i++) idx[i] = i;
	size_t n = std::min(n_confs, pool_size);
	for(size_t i = 0; i < n; i++) {
		size_t j = i + rng.below(pool_size - i);
		std::swap(idx[i], idx[j]);
	}
	idx.resize(n);
	return idx;
}

Json run_committor_shot(Engine &engine, const Ladder &ladder, const std::vector<Json> &pool, int interface, size_t c, int shot, long long seed0, long long max_steps, RecordSink &sink) {
	State start = engine.load(pool[c]);
	RunResult r = engine.run(start, { ladder.B(), ladder.A }, make_seed( { seed0, 999, (long long) c, shot, 3 }), max_steps, true);
	Json rec = Json::object();
	rec["c"] = Json((long long) c);
	rec["shot"] = Json(shot);
	rec["outcome"] = Json(r.event == ladder.B() ? "B" : r.event == ladder.A ? "A" : "timeout");
	rec["steps"] = Json(r.steps);
	rec["cpu"] = Json(r.cpu_s);
	sink.emit(committor_file(interface), rec);
	return rec;
}

}
