/*
 * io.cpp - see io.h.
 */
#include "io.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace oxdiag {

std::string trim(const std::string &s) {
	const size_t b = s.find_first_not_of(" \t\r\n");
	if(b == std::string::npos) {
		return "";
	}
	return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

std::vector<std::string> split(const std::string &s, char sep) {
	std::vector<std::string> out;
	std::string cur;
	std::istringstream in(s);
	while(std::getline(in, cur, sep)) {
		cur = trim(cur);
		if(!cur.empty()) {
			out.push_back(cur);
		}
	}
	return out;
}

// ---------------------------------------------------------------- input file
void DiagInput::read_file(const std::string &filename) {
	std::ifstream in(filename.c_str());
	if(!in.good()) {
		diag_error("(oxDNA_diag) cannot open input file '%s'", filename.c_str());
	}
	std::string line;
	int lineno = 0;
	while(std::getline(in, line)) {
		lineno++;
		const size_t hash = line.find('#');
		if(hash != std::string::npos) {
			line = line.substr(0, hash);
		}
		line = trim(line);
		if(line.empty()) {
			continue;
		}
		const size_t eq = line.find('=');
		if(eq == std::string::npos) {
			diag_error("(oxDNA_diag) %s line %d: expected 'key = value', got '%s'", filename.c_str(), lineno, line.c_str());
		}
		set(trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
	}
}

void DiagInput::set(const std::string &key, const std::string &value) {
	_values[key] = value;
}

std::string DiagInput::get_string(const std::string &key, const std::string &def, bool required) {
	std::map<std::string, std::string>::const_iterator it = _values.find(key);
	if(it == _values.end()) {
		if(required) {
			diag_error("(oxDNA_diag) required key '%s' is missing from the input", key.c_str());
		}
		return def;
	}
	_read[key] = true;
	return it->second;
}

double DiagInput::get_double(const std::string &key, double def, bool required) {
	if(!has(key)) {
		if(required) {
			get_string(key, "", true); // throws the "missing key" error
		}
		return def;
	}
	const std::string s = get_string(key, "");
	char *end = nullptr;
	const double v = std::strtod(s.c_str(), &end);
	if(end == s.c_str() || *end != '\0') {
		diag_error("(oxDNA_diag) key '%s': '%s' is not a number", key.c_str(), s.c_str());
	}
	return v;
}

long DiagInput::get_int(const std::string &key, long def, bool required) {
	return (long) std::llround(get_double(key, (double) def, required));
}

bool DiagInput::get_bool(const std::string &key, bool def) {
	if(!has(key)) {
		return def;
	}
	const std::string s = get_string(key, "");
	if(s == "1" || s == "true" || s == "yes" || s == "True") {
		return true;
	}
	if(s == "0" || s == "false" || s == "no" || s == "False") {
		return false;
	}
	diag_error("(oxDNA_diag) key '%s': '%s' is not a boolean", key.c_str(), s.c_str());
	return def;
}

std::vector<std::string> DiagInput::get_list(const std::string &key, bool required) {
	return split(get_string(key, "", required), ',');
}

Vec DiagInput::get_doubles(const std::string &key, bool required) {
	Vec v;
	const std::vector<std::string> items = get_list(key, required);
	for(size_t i = 0; i < items.size(); i++) {
		char *end = nullptr;
		v.push_back(std::strtod(items[i].c_str(), &end));
		if(end == items[i].c_str() || *end != '\0') {
			diag_error("(oxDNA_diag) key '%s': '%s' is not a number", key.c_str(), items[i].c_str());
		}
	}
	return v;
}

std::vector<std::string> DiagInput::unused_keys() const {
	std::vector<std::string> out;
	for(std::map<std::string, std::string>::const_iterator it = _values.begin(); it != _values.end(); ++it) {
		if(!_read.count(it->first)) {
			out.push_back(it->first);
		}
	}
	return out;
}

// ---------------------------------------------------------------- data files
static std::vector<Vec> parse_numeric_lines(const std::string &filename, std::vector<std::string> *comments) {
	std::ifstream in(filename.c_str());
	if(!in.good()) {
		diag_error("(oxDNA_diag) cannot open data file '%s'", filename.c_str());
	}
	std::vector<Vec> rows;
	std::string line;
	int lineno = 0;
	while(std::getline(in, line)) {
		lineno++;
		line = trim(line);
		if(line.empty()) {
			continue;
		}
		if(line[0] == '#') {
			if(comments) {
				comments->push_back(line);
			}
			continue;
		}
		for(size_t i = 0; i < line.size(); i++) {
			if(line[i] == ',') {
				line[i] = ' ';
			}
		}
		std::istringstream ls(line);
		Vec row;
		std::string tok;
		while(ls >> tok) {
			char *end = nullptr;
			const double v = std::strtod(tok.c_str(), &end);
			if(end == tok.c_str() || *end != '\0') {
				diag_error("(oxDNA_diag) %s line %d: '%s' is not a number", filename.c_str(), lineno, tok.c_str());
			}
			row.push_back(v);
		}
		if(!rows.empty() && row.size() != rows[0].size()) {
			diag_error("(oxDNA_diag) %s line %d: %d columns, expected %d", filename.c_str(), lineno, (int) row.size(), (int) rows[0].size());
		}
		rows.push_back(row);
	}
	return rows;
}

std::vector<Vec> read_columns(const std::string &filename) {
	const std::vector<Vec> rows = parse_numeric_lines(filename, nullptr);
	std::vector<Vec> cols(rows.empty() ? 0 : rows[0].size(), Vec(rows.size()));
	for(size_t i = 0; i < rows.size(); i++) {
		for(size_t j = 0; j < rows[i].size(); j++) {
			cols[j][i] = rows[i][j];
		}
	}
	return cols;
}

Vec read_series(const std::string &filename, size_t column, size_t skip) {
	const std::vector<Vec> cols = read_columns(filename);
	if(column >= cols.size()) {
		diag_error("(oxDNA_diag) %s has %d columns, column %d requested", filename.c_str(), (int) cols.size(), (int) column);
	}
	if(skip >= cols[column].size()) {
		diag_error("(oxDNA_diag) %s: skip=%d discards all %d rows", filename.c_str(), (int) skip, (int) cols[column].size());
	}
	return Vec(cols[column].begin() + skip, cols[column].end());
}

ExchangeLog read_exchange_log(const std::string &filename) {
	std::vector<std::string> comments;
	const std::vector<Vec> rows = parse_numeric_lines(filename, &comments);
	if(rows.empty() || rows[0].size() < 3 || (rows[0].size() - 1) % 2 != 0) {
		diag_error("(oxDNA_diag) %s: an exchange log needs 1 + 2K columns (block, K coordinates, K replica assignments)", filename.c_str());
	}
	const size_t K = (rows[0].size() - 1) / 2;
	int parity = 0;
	for(size_t i = 0; i < comments.size(); i++) {
		const size_t p = comments[i].find("parity_start");
		if(p != std::string::npos) {
			parity = std::atoi(comments[i].substr(comments[i].find('=', p) + 1).c_str());
		}
	}
	ExchangeLog log(rows.size(), K, parity);
	for(size_t b = 0; b < rows.size(); b++) {
		for(size_t k = 0; k < K; k++) {
			log.x(b, k) = rows[b][1 + k];
			log.a(b, k) = (int) std::llround(rows[b][1 + K + k]);
		}
	}
	return log;
}

void write_exchange_log(const ExchangeLog &log, const std::string &filename) {
	std::ofstream out(filename.c_str());
	out << std::setprecision(17) << "# parity_start = " << log.parity_start << "\n";
	for(size_t b = 0; b < log.n_blocks; b++) {
		out << b;
		for(size_t k = 0; k < log.n_windows; k++) {
			out << " " << log.x(b, k);
		}
		for(size_t k = 0; k < log.n_windows; k++) {
			out << " " << log.a(b, k);
		}
		out << "\n";
	}
}

DTraj read_dtraj(const std::string &filename) {
	const std::vector<Vec> rows = parse_numeric_lines(filename, nullptr);
	DTraj d;
	for(size_t i = 0; i < rows.size(); i++) {
		for(size_t j = 0; j < rows[i].size(); j++) {
			d.push_back((int) std::llround(rows[i][j]));
		}
	}
	return d;
}

void read_histogram(const std::string &filename, Vec &index, Vec &weighted, Vec &reweighted) {
	const std::vector<Vec> rows = parse_numeric_lines(filename, nullptr);
	if(rows.empty() || rows[0].size() < 3) {
		diag_error("(oxDNA_diag) %s: a 1-D histogram file has the columns 'index weighted reweighted ...'", filename.c_str());
	}
	for(size_t i = 0; i < rows.size(); i++) {
		index.push_back(rows[i][0]);
		weighted.push_back(rows[i][1]);
		reweighted.push_back(rows[i][2]);
	}
}

void read_shots(const std::string &filename, Vec &k, Vec &n) {
	const std::vector<Vec> rows = parse_numeric_lines(filename, nullptr);
	for(size_t i = 0; i < rows.size(); i++) {
		if(rows[i].size() < 2 || rows[i][1] <= 0. || rows[i][0] < 0. || rows[i][0] > rows[i][1]) {
			diag_error("(oxDNA_diag) %s row %d: expected 'successes shots' with 0 <= successes <= shots", filename.c_str(), (int) i + 1);
		}
		k.push_back(rows[i][0]);
		n.push_back(rows[i][1]);
	}
}

// ---------------------------------------------------------------- JSON writer
std::string JsonWriter::number(double v) {
	if(std::isnan(v)) {
		return "null";
	}
	if(std::isinf(v)) {
		return v > 0 ? "\"inf\"" : "\"-inf\"";
	}
	char buf[40];
	std::snprintf(buf, sizeof(buf), "%.17g", v);
	return buf;
}

std::string JsonWriter::quote(const std::string &s) {
	std::string o = "\"";
	for(size_t i = 0; i < s.size(); i++) {
		if(s[i] == '"' || s[i] == '\\') {
			o += '\\';
		}
		o += s[i];
	}
	return o + "\"";
}

void JsonWriter::prefix(const std::string &key) {
	if(!_first.back()) {
		_out << ",";
	}
	_first.back() = false;
	_out << "\n" << std::string(2 * (_first.size() - 1), ' ');
	if(!key.empty()) {
		_out << quote(key) << ": ";
	}
}

JsonWriter &JsonWriter::begin_object(const std::string &key) {
	prefix(key);
	_out << "{";
	_first.push_back(true);
	return *this;
}

JsonWriter &JsonWriter::end_object() {
	_first.pop_back();
	_out << "\n" << std::string(2 * (_first.size() - 1), ' ') << "}";
	if(_first.size() == 1) {
		_out << "\n";
	}
	return *this;
}

JsonWriter &JsonWriter::begin_array(const std::string &key) {
	prefix(key);
	_out << "[";
	_first.push_back(true);
	return *this;
}

JsonWriter &JsonWriter::end_array() {
	_first.pop_back();
	_out << "\n" << std::string(2 * (_first.size() - 1), ' ') << "]";
	return *this;
}

JsonWriter &JsonWriter::value(const std::string &key, double v) {
	prefix(key);
	_out << number(v);
	return *this;
}

JsonWriter &JsonWriter::value(const std::string &key, long v) {
	prefix(key);
	_out << v;
	return *this;
}

JsonWriter &JsonWriter::value(const std::string &key, bool v) {
	prefix(key);
	_out << (v ? "true" : "false");
	return *this;
}

JsonWriter &JsonWriter::value(const std::string &key, const std::string &v) {
	prefix(key);
	_out << quote(v);
	return *this;
}

JsonWriter &JsonWriter::array(const std::string &key, const Vec &v) {
	prefix(key);
	_out << "[";
	for(size_t i = 0; i < v.size(); i++) {
		_out << (i ? ", " : "") << number(v[i]);
	}
	_out << "]";
	return *this;
}

JsonWriter &JsonWriter::array(const std::string &key, const std::vector<int> &v) {
	prefix(key);
	_out << "[";
	for(size_t i = 0; i < v.size(); i++) {
		_out << (i ? ", " : "") << v[i];
	}
	_out << "]";
	return *this;
}

JsonWriter &JsonWriter::array(const std::string &key, const std::vector<size_t> &v) {
	prefix(key);
	_out << "[";
	for(size_t i = 0; i < v.size(); i++) {
		_out << (i ? ", " : "") << v[i];
	}
	_out << "]";
	return *this;
}

JsonWriter &JsonWriter::array(const std::string &key, const std::vector<bool> &v) {
	prefix(key);
	_out << "[";
	for(size_t i = 0; i < v.size(); i++) {
		_out << (i ? ", " : "") << (v[i] ? "true" : "false");
	}
	_out << "]";
	return *this;
}

JsonWriter &JsonWriter::array(const std::string &key, const std::vector<std::string> &v) {
	prefix(key);
	_out << "[";
	for(size_t i = 0; i < v.size(); i++) {
		_out << (i ? ", " : "") << quote(v[i]);
	}
	_out << "]";
	return *this;
}

}
