/**
 * @file Features.cpp
 *
 * RMSD: with centred point sets x and r and the 3x3 correlation matrix R = sum x_i r_i^T, the
 * largest eigenvalue l of Horn's symmetric 4x4 matrix N(R) gives min RMSD^2 = (|x|^2 + |r|^2 - 2 l) / n,
 * and the optimum is a proper rotation (no reflections), as in the Python reference (Kabsch with
 * determinant correction). The 4x4 eigenproblem uses the Jacobi solver of LinearAlgebra.
 */
#include "Features.h"

#include "LinearAlgebra.h"
#include "../Utilities/oxDNAException.h"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace msm {

namespace {

std::vector<double> split_numbers(const std::string &line, const std::string &where) {
	std::vector<double> v;
	const char *p = line.c_str();
	char *end;
	while(true) {
		while(*p == ' ' || *p == '\t' || *p == '\r') p++;
		if(*p == '\0') break;
		double x = strtod(p, &end);
		if(end == p) {
			throw oxDNAException("%s: non-numeric field in '%s'", where.c_str(), line.c_str());
		}
		v.push_back(x);
		p = end;
	}
	return v;
}

}

ConfReader::ConfReader(const std::string &path, int n_particles) : _path(path), _n(n_particles), _in(path) {
	if(!_in) {
		throw oxDNAException("Cannot open configuration file '%s'", path.c_str());
	}
}

bool ConfReader::next(Frame &f) {
	std::string l1, l2, l3;
	if(!std::getline(_in, l1)) {
		return false;
	}
	if(!std::getline(_in, l2) || !std::getline(_in, l3) || l1.compare(0, 3, "t =") != 0 || l2.compare(0, 3, "b =") != 0 || l3.compare(0, 3, "E =") != 0) {
		throw oxDNAException("%s: frame %d: malformed header (need 't =', 'b =', 'E =' lines)", _path.c_str(), _index);
	}
	std::string where = _path + ": frame " + std::to_string(_index);
	f.t = split_numbers(l1.substr(3), where).at(0);
	auto b = split_numbers(l2.substr(3), where);
	auto e = split_numbers(l3.substr(3), where);
	for(int k = 0; k < 3; k++) {
		f.box[k] = b.at(k);
		f.energy[k] = k < (int) e.size() ? e[k] : 0.;
	}
	f.pos.resize(3 * _n);
	f.a1.resize(3 * _n);
	f.a3.resize(3 * _n);
	std::string line;
	for(int i = 0; i < _n; i++) {
		if(!std::getline(_in, line)) {
			throw oxDNAException("%s: truncated frame %d (expected %d particle lines)", _path.c_str(), _index, _n);
		}
		auto v = split_numbers(line, where);
		if(v.size() != 9 && v.size() != 15) {
			throw oxDNAException("%s: frame %d, particle %d: %d columns (need 9 or 15)", _path.c_str(), _index, i, (int) v.size());
		}
		for(int k = 0; k < 3; k++) {
			f.pos[3 * i + k] = v[k];
			f.a1[3 * i + k] = v[3 + k];
			f.a3[3 * i + k] = v[6 + k];
		}
	}
	_index++;
	return true;
}

int topology_size(const std::string &path) {
	std::ifstream in(path);
	std::string line;
	if(!in || !std::getline(in, line)) {
		throw oxDNAException("Cannot read topology '%s'", path.c_str());
	}
	std::istringstream ss(line);
	int n = 0;
	if(!(ss >> n) || n <= 0) {
		throw oxDNAException("%s:1: the header must start with the number of nucleotides", path.c_str());
	}
	return n;
}

Frame read_frame(const std::string &path, int n_particles, int index) {
	ConfReader r(path, n_particles);
	Frame f;
	for(int i = 0; i <= index; i++) {
		if(!r.next(f)) {
			throw oxDNAException("%s: no frame %d", path.c_str(), index);
		}
	}
	return f;
}

void write_conf(const std::string &path, const Frame &f) {
	FILE *out = fopen(path.c_str(), "w");
	if(!out) {
		throw oxDNAException("Cannot write '%s'", path.c_str());
	}
	fprintf(out, "t = %.0f\nb = %.10g %.10g %.10g\nE = %.10g %.10g %.10g\n", f.t, f.box[0], f.box[1], f.box[2], f.energy[0], f.energy[1], f.energy[2]);
	for(int i = 0; i < f.n(); i++) {
		// velocities and angular momenta are zero: the thermostat of the run refreshes them (refresh_vel = 1)
		fprintf(out, "%.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g 0 0 0 0 0 0\n", f.pos[3 * i], f.pos[3 * i + 1], f.pos[3 * i + 2], f.a1[3 * i],
				f.a1[3 * i + 1], f.a1[3 * i + 2], f.a3[3 * i], f.a3[3 * i + 1], f.a3[3 * i + 2]);
	}
	fclose(out);
}

std::vector<std::vector<double>> read_columns(const std::string &path, int skip_rows) {
	std::ifstream in(path);
	if(!in) {
		throw oxDNAException("Cannot open '%s'", path.c_str());
	}
	std::vector<std::vector<double>> rows;
	std::string line;
	int lineno = 0;
	while(std::getline(in, line)) {
		lineno++;
		size_t first = line.find_first_not_of(" \t\r");
		if(first == std::string::npos || line[first] == '#') continue;
		rows.push_back(split_numbers(line, path + ":" + std::to_string(lineno)));
		if(rows.size() > 1 && rows.back().size() != rows.front().size()) {
			throw oxDNAException("%s:%d: %d columns, previous rows have %d", path.c_str(), lineno, (int) rows.back().size(), (int) rows.front().size());
		}
	}
	if((int) rows.size() >= skip_rows) {
		rows.erase(rows.begin(), rows.begin() + skip_rows);
	}
	return rows;
}

double kabsch_rmsd(const std::vector<double> &x, const std::vector<double> &r) {
	const int n = (int) x.size() / 3;
	if(x.size() != r.size() || n == 0) {
		throw oxDNAException("kabsch_rmsd: point sets of different size");
	}
	double cx[3] = {0, 0, 0}, cr[3] = {0, 0, 0};
	for(int i = 0; i < n; i++) {
		for(int k = 0; k < 3; k++) {
			cx[k] += x[3 * i + k];
			cr[k] += r[3 * i + k];
		}
	}
	for(int k = 0; k < 3; k++) {
		cx[k] /= n;
		cr[k] /= n;
	}
	double s[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
	double e0 = 0.;
	for(int i = 0; i < n; i++) {
		double a[3], b[3];
		for(int k = 0; k < 3; k++) {
			a[k] = x[3 * i + k] - cx[k];
			b[k] = r[3 * i + k] - cr[k];
			e0 += a[k] * a[k] + b[k] * b[k];
		}
		for(int p = 0; p < 3; p++) {
			for(int q = 0; q < 3; q++) s[p][q] += a[p] * b[q];
		}
	}
	Matrix nm(4, 4);
	nm(0, 0) = s[0][0] + s[1][1] + s[2][2];
	nm(0, 1) = s[1][2] - s[2][1];
	nm(0, 2) = s[2][0] - s[0][2];
	nm(0, 3) = s[0][1] - s[1][0];
	nm(1, 1) = s[0][0] - s[1][1] - s[2][2];
	nm(1, 2) = s[0][1] + s[1][0];
	nm(1, 3) = s[2][0] + s[0][2];
	nm(2, 2) = -s[0][0] + s[1][1] - s[2][2];
	nm(2, 3) = s[1][2] + s[2][1];
	nm(3, 3) = -s[0][0] - s[1][1] + s[2][2];
	for(int i = 0; i < 4; i++) {
		for(int j = 0; j < i; j++) nm(i, j) = nm(j, i);
	}
	std::vector<double> w;
	Matrix v;
	symmetric_eigen(nm, w, v);
	double msd = (e0 - 2. * w[0]) / n;
	return std::sqrt(std::max(msd, 0.));
}

std::vector<double> load_run_features(const std::string &run_dir, const FeatureSpec &spec, const Frame *reference) {
	auto obs = read_columns(run_dir + "/" + spec.obs_file, spec.obs_skip_rows);
	const int d = spec.dim();
	std::vector<double> out;
	out.reserve(obs.size() * d);
	for(const auto &row : obs) {
		for(int c : spec.obs_columns) {
			if(c < 0 || c >= (int) row.size()) {
				throw oxDNAException("%s/%s: column %d does not exist (%d columns)", run_dir.c_str(), spec.obs_file.c_str(), c, (int) row.size());
			}
			out.push_back(row[c]);
		}
		out.resize(out.size() + (d - (int) spec.obs_columns.size()), 0.);
	}
	if(!spec.trajectory_file.empty()) {
		if(!reference) {
			throw oxDNAException("an RMSD feature needs rmsd_reference");
		}
		ConfReader reader(run_dir + "/" + spec.trajectory_file, spec.n_particles);
		Frame f;
		size_t i = 0;
		while(reader.next(f)) {
			if(i >= obs.size()) {
				throw oxDNAException("%s: more trajectory frames than observable rows (%d)", run_dir.c_str(), (int) obs.size());
			}
			out[i * d + d - 1] = kabsch_rmsd(f.pos, reference->pos);
			i++;
		}
		if(i != obs.size()) {
			throw oxDNAException("%s: %d trajectory frames but %d observable rows", run_dir.c_str(), (int) i, (int) obs.size());
		}
	}
	return out;
}

}
