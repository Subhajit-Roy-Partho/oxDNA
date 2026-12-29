/**
 * @file    FFSJson.h
 *
 * Minimal JSON value used by the FFS tool for its restart files (jsonl) and reports.
 *
 * Why it exists: the FFS driver stores every finished trial as one JSON object per line, in the same layout as the
 * Python reference driver (utils/ffs/ffs_core.py), so that the two drivers can read each other's files. No JSON library
 * is vendored by oxDNA (nlohmann is optional), and the subset needed here is small: null, bool, integers, doubles,
 * strings, arrays and objects with insertion order preserved. NaN and Infinity are read and written like Python does.
 */
#ifndef FFSJSON_H_
#define FFSJSON_H_

#include <string>
#include <utility>
#include <vector>

namespace oxffs {

class Json {
public:
	enum Type {
		NUL, BOOL, INT, DOUBLE, STRING, ARRAY, OBJECT
	};

	Json() : _type(NUL), _i(0), _d(0.) {}
	Json(bool b) : _type(BOOL), _i(b ? 1 : 0), _d(0.) {}
	Json(int i) : _type(INT), _i(i), _d(0.) {}
	Json(long long i) : _type(INT), _i(i), _d(0.) {}
	Json(double d) : _type(DOUBLE), _i(0), _d(d) {}
	Json(const char *s) : _type(STRING), _i(0), _d(0.), _s(s) {}
	Json(const std::string &s) : _type(STRING), _i(0), _d(0.), _s(s) {}

	static Json array() { Json j; j._type = ARRAY; return j; }
	static Json object() { Json j; j._type = OBJECT; return j; }

	/// Parses one JSON document. Throws oxDNAException with the position of the error.
	static Json parse(const std::string &text);

	Type type() const { return _type; }
	bool is_null() const { return _type == NUL; }
	bool is_number() const { return _type == INT || _type == DOUBLE; }
	bool is_string() const { return _type == STRING; }
	bool is_array() const { return _type == ARRAY; }
	bool is_object() const { return _type == OBJECT; }

	bool as_bool() const;
	long long as_int() const;
	/// Integers convert to double; null converts to NaN (like the Python driver writes NaN for undefined numbers).
	double as_double() const;
	const std::string &as_string() const;

	// arrays
	size_t size() const { return _type == ARRAY ? _items.size() : _members.size(); }
	const Json &operator[](size_t i) const { return _items[i]; }
	void push_back(const Json &j);
	const std::vector<Json> &items() const { return _items; }

	// objects (insertion order is kept)
	bool has(const std::string &key) const;
	/// Returns the member or a null Json if it does not exist.
	const Json &get(const std::string &key) const;
	/// Returns the member, creating a null one if it does not exist.
	Json &operator[](const std::string &key);
	const std::vector<std::pair<std::string, Json> > &members() const { return _members; }

	/// Compact one-line serialisation (what a jsonl file needs). Pretty printing: indent > 0.
	std::string dump(int indent = 0) const;

private:
	void _dump(std::string &out, int indent, int level) const;

	Type _type;
	long long _i;
	double _d;
	std::string _s;
	std::vector<Json> _items;
	std::vector<std::pair<std::string, Json> > _members;
};

}

#endif /* FFSJSON_H_ */
