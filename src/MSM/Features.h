/**
 * @file Features.h
 *
 * Reading oxDNA output for the MSM tools, streaming (one frame in memory at a time):
 *  - ConfReader: configuration / trajectory files (t =, b =, E = header + one line per nucleotide)
 *  - read_columns: numeric data_output files (e.g. obs.dat written by `data_output_N`)
 *  - kabsch_rmsd: minimum RMSD after optimal superposition (Horn's quaternion method)
 *  - load_run_features: the features of one finished run (selected observable columns + optional RMSD)
 *  - write_conf: start configuration for a new run
 * Port of the reader/feature parts of utils/enh_msm/oxdna_io.py and examples/hairpin/hairpin_features.py.
 */
#ifndef MSM_FEATURES_H_
#define MSM_FEATURES_H_

#include "KMeans.h"

#include <fstream>
#include <string>
#include <vector>

namespace msm {

struct Frame {
	double t = 0.;
	double box[3] = {0., 0., 0.};
	double energy[3] = {0., 0., 0.};
	std::vector<double> pos, a1, a3;  ///< 3 numbers per nucleotide (centres of mass, orientation vectors)
	int n() const { return (int) pos.size() / 3; }
};

class ConfReader {
public:
	/// @param n_particles number of nucleotides per frame (from the topology)
	ConfReader(const std::string &path, int n_particles);
	/// read the next frame; returns false at the end of the file. Throws oxDNAException (with file and frame) on malformed input.
	bool next(Frame &frame);
	int frames_read() const { return _index; }

private:
	std::string _path;
	int _n;
	int _index = 0;
	std::ifstream _in;
};

/// number of particles in the first line of an oxDNA topology file (old and new format)
int topology_size(const std::string &path);

/// read frame `index` of a file
Frame read_frame(const std::string &path, int n_particles, int index);
void write_conf(const std::string &path, const Frame &frame);

/// whitespace separated numeric file; lines starting with # are skipped; all rows must have the same width
std::vector<std::vector<double>> read_columns(const std::string &path, int skip_rows = 0);

/// Minimum RMSD between two sets of n points (3n numbers each) after optimal rotation and translation.
double kabsch_rmsd(const std::vector<double> &x, const std::vector<double> &ref);

/// Selects what a run contributes as features.
struct FeatureSpec {
	std::string obs_file = "obs.dat";
	std::vector<int> obs_columns;        ///< 0-based columns of the observable file
	int obs_skip_rows = 0;               ///< leading rows to drop (1: the step-0 row of data_output files)
	std::string trajectory_file;         ///< if non-empty, one RMSD feature per frame is appended
	std::string rmsd_reference;          ///< configuration file with the native structure
	int n_particles = 0;                 ///< nucleotides per frame (needed for the RMSD)
	int dim() const { return (int) obs_columns.size() + (trajectory_file.empty() ? 0 : 1); }
};

/// Features of one run directory: obs columns (+ RMSD) per frame; row i of the result is frame i of the trajectory.
std::vector<double> load_run_features(const std::string &run_dir, const FeatureSpec &spec, const Frame *reference);

}

#endif /* MSM_FEATURES_H_ */
