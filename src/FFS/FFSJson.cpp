/**
 * @file    FFSJson.cpp
 *
 * Recursive-descent parser and serialiser for the JSON subset described in FFSJson.h.
 */
#include "FFSJson.h"
#include "../Utilities/oxDNAException.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace oxffs {

namespace {

const Json NULL_JSON;

struct Parser {
	const std::string &s;
	size_t pos = 0;

	Parser(const std::string &text) : s(text) {}

	[[noreturn]] void fail(const char *what) {
		throw oxDNAException("JSON parse error at offset %zu: %s", pos, what);
	}

	void skip_ws() {
		while(pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) pos++;
	}

	bool consume(const char *lit) {
		size_t n = strlen(lit);
		if(s.compare(pos, n, lit) == 0) {
			pos += n;
			return true;
		}
		return false;
	}

	Json value() {
		skip_ws();
		if(pos >= s.size()) fail("unexpected end of input");
		char c = s[pos];
		if(c == '{') return object();
		if(c == '[') return array();
		if(c == '"') return Json(string());
		if(consume("true")) return Json(true);
		if(consume("false")) return Json(false);
		if(consume("null")) return Json();
		if(consume("NaN")) return Json(std::nan(""));
		if(consume("Infinity")) return Json(INFINITY);
		if(consume("-Infinity")) return Json(-INFINITY);
		return number();
	}

	Json number() {
		size_t start = pos;
		bool is_int = true;
		if(pos < s.size() && (s[pos] == '-' || s[pos] == '+')) pos++;
		while(pos < s.size()) {
			char c = s[pos];
			if(c >= '0' && c <= '9') pos++;
			else if(c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+') {
				is_int = false;
				pos++;
			}
			else break;
		}
		if(pos == start) fail("a value was expected");
		std::string tok = s.substr(start, pos - start);
		char *end = nullptr;
		if(is_int) {
			errno = 0;
			long long v = strtoll(tok.c_str(), &end, 10);
			if(*end != '\0') fail("malformed number");
			if(errno == 0) return Json(v);
		}
		double d = strtod(tok.c_str(), &end);
		if(*end != '\0') fail("malformed number");
		return Json(d);
	}

	std::string string() {
		std::string out;
		pos++; // opening quote
		while(true) {
			if(pos >= s.size()) fail("unterminated string");
			char c = s[pos++];
			if(c == '"') break;
			if(c != '\\') {
				out.push_back(c);
				continue;
			}
			if(pos >= s.size()) fail("unterminated escape");
			char e = s[pos++];
			switch(e) {
			case '"': out.push_back('"'); break;
			case '\\': out.push_back('\\'); break;
			case '/': out.push_back('/'); break;
			case 'b': out.push_back('\b'); break;
			case 'f': out.push_back('\f'); break;
			case 'n': out.push_back('\n'); break;
			case 'r': out.push_back('\r'); break;
			case 't': out.push_back('\t'); break;
			case 'u': {
				if(pos + 4 > s.size()) fail("truncated \\u escape");
				unsigned cp = (unsigned) strtoul(s.substr(pos, 4).c_str(), nullptr, 16);
				pos += 4;
				// code points above the BMP are not produced by this tool; surrogates are copied as 3-byte sequences
				if(cp < 0x80) out.push_back((char) cp);
				else if(cp < 0x800) {
					out.push_back((char) (0xC0 | (cp >> 6)));
					out.push_back((char) (0x80 | (cp & 0x3F)));
				}
				else {
					out.push_back((char) (0xE0 | (cp >> 12)));
					out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
					out.push_back((char) (0x80 | (cp & 0x3F)));
				}
				break;
			}
			default:
				fail("unknown escape");
			}
		}
		return out;
	}

	Json array() {
		Json a = Json::array();
		pos++;
		skip_ws();
		if(pos < s.size() && s[pos] == ']') {
			pos++;
			return a;
		}
		while(true) {
			a.push_back(value());
			skip_ws();
			if(pos >= s.size()) fail("unterminated array");
			if(s[pos] == ',') {
				pos++;
				continue;
			}
			if(s[pos] == ']') {
				pos++;
				return a;
			}
			fail("',' or ']' expected");
		}
	}

	Json object() {
		Json o = Json::object();
		pos++;
		skip_ws();
		if(pos < s.size() && s[pos] == '}') {
			pos++;
			return o;
		}
		while(true) {
			skip_ws();
			if(pos >= s.size() || s[pos] != '"') fail("object key expected");
			std::string key = string();
			skip_ws();
			if(pos >= s.size() || s[pos] != ':') fail("':' expected");
			pos++;
			o[key] = value();
			skip_ws();
			if(pos >= s.size()) fail("unterminated object");
			if(s[pos] == ',') {
				pos++;
				continue;
			}
			if(s[pos] == '}') {
				pos++;
				return o;
			}
			fail("',' or '}' expected");
		}
	}
};

void dump_string(std::string &out, const std::string &s) {
	out.push_back('"');
	for(unsigned char c : s) {
		switch(c) {
		case '"': out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		default:
			if(c < 0x20) {
				char buf[8];
				snprintf(buf, sizeof(buf), "\\u%04x", c);
				out += buf;
			}
			else out.push_back((char) c);
		}
	}
	out.push_back('"');
}

}

Json Json::parse(const std::string &text) {
	Parser p(text);
	Json v = p.value();
	p.skip_ws();
	if(p.pos != text.size()) p.fail("trailing characters after the document");
	return v;
}

bool Json::as_bool() const {
	if(_type != BOOL) throw oxDNAException("JSON value is not a boolean");
	return _i != 0;
}

long long Json::as_int() const {
	if(_type == INT || _type == BOOL) return _i;
	if(_type == DOUBLE) return (long long) _d;
	throw oxDNAException("JSON value is not a number");
}

double Json::as_double() const {
	if(_type == INT) return (double) _i;
	if(_type == DOUBLE) return _d;
	if(_type == NUL) return std::nan("");
	throw oxDNAException("JSON value is not a number");
}

const std::string &Json::as_string() const {
	if(_type != STRING) throw oxDNAException("JSON value is not a string");
	return _s;
}

void Json::push_back(const Json &j) {
	if(_type == NUL) _type = ARRAY;
	if(_type != ARRAY) throw oxDNAException("push_back on a JSON value that is not an array");
	_items.push_back(j);
}

bool Json::has(const std::string &key) const {
	for(auto &m : _members) {
		if(m.first == key) return true;
	}
	return false;
}

const Json &Json::get(const std::string &key) const {
	for(auto &m : _members) {
		if(m.first == key) return m.second;
	}
	return NULL_JSON;
}

Json &Json::operator[](const std::string &key) {
	if(_type == NUL) _type = OBJECT;
	if(_type != OBJECT) throw oxDNAException("member access on a JSON value that is not an object");
	for(auto &m : _members) {
		if(m.first == key) return m.second;
	}
	_members.emplace_back(key, Json());
	return _members.back().second;
}

std::string Json::dump(int indent) const {
	std::string out;
	_dump(out, indent, 0);
	return out;
}

void Json::_dump(std::string &out, int indent, int level) const {
	auto newline = [&](int lvl) {
		if(indent > 0) {
			out.push_back('\n');
			out.append((size_t) (indent * lvl), ' ');
		}
	};

	switch(_type) {
	case NUL: out += "null"; break;
	case BOOL: out += _i ? "true" : "false"; break;
	case INT: out += std::to_string(_i); break;
	case DOUBLE: {
		if(std::isnan(_d)) out += "NaN";
		else if(std::isinf(_d)) out += _d > 0 ? "Infinity" : "-Infinity";
		else {
			char buf[40];
			snprintf(buf, sizeof(buf), "%.17g", _d);
			// keep the value a double on re-reading (Python writes 1.0, not 1)
			if(!strpbrk(buf, ".eE")) strcat(buf, ".0");
			out += buf;
		}
		break;
	}
	case STRING: dump_string(out, _s); break;
	case ARRAY:
		if(_items.empty()) {
			out += "[]";
			break;
		}
		out.push_back('[');
		for(size_t i = 0; i < _items.size(); i++) {
			if(i) out.push_back(',');
			newline(level + 1);
			_items[i]._dump(out, indent, level + 1);
		}
		newline(level);
		out.push_back(']');
		break;
	case OBJECT:
		if(_members.empty()) {
			out += "{}";
			break;
		}
		out.push_back('{');
		for(size_t i = 0; i < _members.size(); i++) {
			if(i) out.push_back(',');
			newline(level + 1);
			dump_string(out, _members[i].first);
			out.push_back(':');
			if(indent > 0) out.push_back(' ');
			_members[i].second._dump(out, indent, level + 1);
		}
		newline(level);
		out.push_back('}');
		break;
	}
}

}
