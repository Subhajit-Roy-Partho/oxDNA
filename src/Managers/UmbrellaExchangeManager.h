/**
 * @file    UmbrellaExchangeManager.h
 * @brief   Replica-exchange umbrella sampling ("window exchange") for MD, one MPI rank per window.
 *
 * Every rank runs the ordinary MD backend (CPU or CUDA) of oxDNA with a harmonic restraint on the distance of two particles, built from a
 * symmetric pair of `mutual_trap` forces. After each block of `umbrex_block_steps` steps the ranks all-gather the restrained distance and
 * swap window parameters (centre r0 and stiffness) between neighbouring windows with the Metropolis rule of Utilities/UmbrellaExchange.h.
 * Configurations and velocities never move: only two numbers of each trap change, and on CUDA they reach the GPU through the existing
 * apply_changes_to_simulation_data() path. The program is started as `mpirun -n <windows> oxDNA_umbrex input`.
 *
 * Input keys (all read from the usual oxDNA input file):
 *   umbrex_pair = <p>, <q>            particles whose distance is restrained (and is the collective variable)
 *   umbrex_pairs = p1:q1, p2:q2, ...  alternative to umbrex_pair: a JOINT restraint of several distances, U_w = k_w sum_i (d_i - c_w)^2 / 2 (one symmetric trap pair per
 *                                     pair, same centre and stiffness). The collective variable of the series is the mean distance; the individual distances are logged as d0, d1, ...
 *   umbrex_pbc = <bool>               minimum image for the distance (default true)
 *   umbrex_centers = c0, c1, ...      window centres (one per MPI rank), simulation units
 *   umbrex_stiff = k | k0, k1, ...    harmonic stiffness (energy / length^2): one value or one per window
 *   umbrex_block_steps, umbrex_blocks, umbrex_equil_blocks (blocks without exchange, logged with phase 0, default 0)
 *   umbrex_ramp_blocks = <int>        move the restraint centre linearly from the distance of the starting configuration to the window centre during the
 *                                     first n blocks (default 0 = off; needs n <= umbrex_equil_blocks). A seed that is far from its window would otherwise feel a large force at once.
 *   umbrex_seed = <int>               seed of the shared exchange stream (default 1)
 *   umbrex_rule = metropolis          (negative control: signflip; independent windows: never)
 *   umbrex_ckpt_every = <int>         blocks between checkpoints (default 20), umbrex_keep_ckpt (default 3)
 *   umbrex_outdir = <path>            run directory (default umbrex_run)
 *   umbrex_seed_conf = <path>         optional configuration of the replica that starts in window r; "%d" is replaced by r
 *   umbrex_other_forces_file = <path> optional extra external forces appended to the restraint
 *   umbrex_log_energy = <bool>        add the interaction energy to the series (default true)
 *   umbrex_monitor_<n> = <name> <type> key=value ...   extra scalars logged per block; types:
 *        distance      pair=i:j
 *        mean_distance pairs=i:j,k:l,...
 *        pair_count    pairs=i:j,...  cutoff=0.6 a1max=-0.5 base_offset=0.4   (pairs with base-site distance < cutoff and a1.a1 < a1max)
 *
 * Output in umbrex_outdir: series_rank<r>.dat (block window phase cv monitors... energy), assign.dat, swaps.dat, stats.txt,
 * ckpt_rank<r>_<block>.{conf,state}, rank_<r>/ (the usual oxDNA outputs of rank r, through output_prefix).
 * Restart: run the same command again; the newest block that all ranks have checkpointed is resumed.
 */

#ifndef UMBRELLAEXCHANGEMANAGER_H_
#define UMBRELLAEXCHANGEMANAGER_H_

#include "ParallelManager.h"
#include "../Utilities/UmbrellaExchange.h"

#include <fstream>

class MutualTrap;
class BaseParticle;

class UmbrellaExchangeManager: public ParallelManager {
public:
	UmbrellaExchangeManager(input_file input);
	virtual ~UmbrellaExchangeManager();

	void load_options() override;
	void init() override;
	void run() override;

private:
	struct Monitor {
		std::string name;
		std::string type;
		std::vector<std::pair<int, int>> pairs;
		double cutoff = 0.6, a1max = -0.5, base_offset = 0.4;
	};

	// configuration
	umbrex::Windows _windows;
	umbrex::Rule _rule = umbrex::Rule::METROPOLIS;
	std::vector<std::pair<int, int>> _pairs;   ///< restrained pairs (one for a plain distance window)
	bool _pbc = true, _log_energy = true;
	llint _block_steps = 0, _n_blocks = 0, _equil_blocks = 0, _ramp_blocks = 0;
	uint64_t _exchange_seed = 1;
	int _ckpt_every = 20, _keep_ckpt = 3;
	std::string _outdir, _seed_conf, _other_forces_file, _lastconf_name;
	std::vector<Monitor> _monitors;

	// state, identical on all ranks except where noted
	llint _block = 0;
	std::vector<int> _assign;     ///< window of every replica (= rank)
	umbrex::ExchangeStats _stats;
	std::vector<MutualTrap *> _traps;
	std::string _prefix;          ///< directory of the oxDNA outputs of this rank
	std::ofstream _series, _assign_file, _swaps_file;

	void _parse_monitors();
	std::vector<std::string> _series_header() const;

	// restart
	std::string _ckpt_stem(llint block) const;
	std::vector<llint> _list_checkpoints() const;
	llint _resume_block_agreed_by_all();
	void _read_checkpoint(llint block, std::string &conf_path);
	void _write_checkpoint();
	void _truncate_text_file(const std::string &path, llint block) const;

	// dynamics and measurement
	void _set_window(int window);
	void _run_block_steps(llint n);
	double _distance(int i, int j) const;
	std::vector<double> _pair_distances() const;
	std::vector<double> _measure(double &cv, std::vector<double> &d) const;
	std::string _window_forces_text(int window) const;
	void _check_stop_flag_agreed();
};

#endif /* UMBRELLAEXCHANGEMANAGER_H_ */
