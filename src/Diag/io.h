/*
 * io.h - readers for oxDNA output files, a key = value input-file parser (oxDNA syntax) and a tiny JSON writer.
 *
 * Supported data files (all plain text, '#' starts a comment line):
 *   observable / time-series files   whitespace- or comma-separated columns, e.g. an oxDNA observable output
 *                                    (`step value ...`); one column is selected by index
 *   histogram files                  VMMC `last_hist.dat` / `traj_hist.dat`: "idx[ idx...] weighted_count reweighted_count ..."
 *   exchange logs                    "block x_0 .. x_{K-1} a_0 .. a_{K-1}" (see exchange.h); optional header line
 *                                    "# parity_start = 1"
 *   discrete trajectories            integers, whitespace separated
 *   shooting results                 "k n" per line (successes, shots)
 * The input file of the tool uses the oxDNA syntax (key = value, '#' comments, values may contain commas).
 */
#ifndef OXDIAG_IO_H_
#define OXDIAG_IO_H_

#include "exchange.h"
#include "markov.h"

#include <iosfwd>
#include <map>
#include <string>

namespace oxdiag {

/// Parsed key = value input.  Command-line `key=value` arguments override the file.  Unknown keys are reported.
class DiagInput {
public:
	void read_file(const std::string &filename);
	void set(const std::string &key, const std::string &value);
	bool has(const std::string &key) const { return _values.count(key) > 0; }
	std::string get_string(const std::string &key, const std::string &def, bool required = false);
	double get_double(const std::string &key, double def, bool required = false);
	long get_int(const std::string &key, long def, bool required = false);
	bool get_bool(const std::string &key, bool def);
	std::vector<std::string> get_list(const std::string &key, bool required = false);
	Vec get_doubles(const std::string &key, bool required = false);
	/// keys that were set but never read (typos)
	std::vector<std::string> unused_keys() const;

private:
	std::map<std::string, std::string> _values;
	std::map<std::string, bool> _read;
};

std::vector<std::string> split(const std::string &s, char sep);
std::string trim(const std::string &s);

/// Columns of a numeric text file; rows with fewer columns than the first data row are an error.
std::vector<Vec> read_columns(const std::string &filename);
/// One column (0-based) of a numeric text file, dropping the first `skip` rows.
Vec read_series(const std::string &filename, size_t column, size_t skip = 0);
ExchangeLog read_exchange_log(const std::string &filename);
void write_exchange_log(const ExchangeLog &log, const std::string &filename);
DTraj read_dtraj(const std::string &filename);
/// 1-D VMMC histogram file: bin indices, weighted counts, reweighted (unbiased) counts.
void read_histogram(const std::string &filename, Vec &index, Vec &weighted, Vec &reweighted);
void read_shots(const std::string &filename, Vec &k, Vec &n);

/// Minimal streaming JSON writer (objects, arrays, numbers, strings, booleans; NaN and inf are written as null / strings).
class JsonWriter {
public:
	explicit JsonWriter(std::ostream &out) : _out(out) {}
	JsonWriter &begin_object(const std::string &key = "");
	JsonWriter &end_object();
	JsonWriter &begin_array(const std::string &key = "");
	JsonWriter &end_array();
	JsonWriter &value(const std::string &key, double v);
	JsonWriter &value(const std::string &key, long v);
	JsonWriter &value(const std::string &key, int v) { return value(key, (long) v); }
	JsonWriter &value(const std::string &key, size_t v) { return value(key, (long) v); }
	JsonWriter &value(const std::string &key, bool v);
	JsonWriter &value(const std::string &key, const std::string &v);
	JsonWriter &value(const std::string &key, const char *v) { return value(key, std::string(v)); }
	JsonWriter &array(const std::string &key, const Vec &v);
	JsonWriter &array(const std::string &key, const std::vector<int> &v);
	JsonWriter &array(const std::string &key, const std::vector<size_t> &v);
	JsonWriter &array(const std::string &key, const std::vector<bool> &v);
	JsonWriter &array(const std::string &key, const std::vector<std::string> &v);

private:
	std::ostream &_out;
	std::vector<bool> _first = {true};
	void prefix(const std::string &key);
	static std::string number(double v);
	static std::string quote(const std::string &s);
};

}

#endif
