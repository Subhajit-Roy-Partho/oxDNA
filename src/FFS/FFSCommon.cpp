/**
 * @file    FFSCommon.cpp
 */
#include "FFSCommon.h"
#include "../Utilities/oxDNAException.h"

#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

namespace oxffs {

const char *const WARNING_FILE = "!warning";

Ladder::Ladder(int n_interfaces) {
	if(n_interfaces < 2) {
		throw oxDNAException("FFS needs at least two interfaces (L0 and the final state), %d were defined", n_interfaces);
	}
	for(int i = 0; i < n_interfaces; i++) {
		names.push_back("L" + std::to_string(i));
	}
}

double process_cpu_seconds() {
	timespec ts;
	clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
	return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

double wall_seconds() {
	timespec ts;
	clock_gettime(CLOCK_REALTIME, &ts);
	return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static uint64_t splitmix64(uint64_t &x) {
	uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

uint64_t make_seed(std::initializer_list<long long> ints) {
	uint64_t state = 0x1234ABCD5678EF01ULL;
	for(long long v : ints) {
		// feed the mixed value back so that every argument is avalanched before the next one is added
		uint64_t x = state ^ (uint64_t) (v & 0xFFFFFFFFLL);
		state = splitmix64(x);
	}
	return splitmix64(state) & 0x7FFFFFFFULL;
}

void make_parent_dirs(const std::string &path) {
	for(size_t i = 1; i < path.size(); i++) {
		if(path[i] == '/') {
			std::string dir = path.substr(0, i);
			if(mkdir(dir.c_str(), 0777) != 0 && errno != EEXIST) {
				throw oxDNAException("Cannot create directory '%s': %s", dir.c_str(), strerror(errno));
			}
		}
	}
}

void append_jsonl(const std::string &path, const Json &rec, bool do_fsync) {
	make_parent_dirs(path);
	std::string line = rec.dump() + "\n";
	int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0666);
	if(fd < 0) {
		throw oxDNAException("Cannot open '%s' for appending: %s", path.c_str(), strerror(errno));
	}
	// a killed process can leave a last line without its newline; end it so that the new record starts on its own line
	off_t size = lseek(fd, 0, SEEK_END);
	if(size > 0) {
		char last = '\n';
		int rfd = open(path.c_str(), O_RDONLY);
		if(rfd >= 0) {
			if(pread(rfd, &last, 1, size - 1) != 1) last = '\n';
			close(rfd);
		}
		if(last != '\n') line = "\n" + line;
	}
	ssize_t n = write(fd, line.data(), line.size());
	if(n != (ssize_t) line.size()) {
		int err = errno;
		close(fd);
		throw oxDNAException("Short write to '%s': %s", path.c_str(), strerror(err));
	}
	if(do_fsync) fsync(fd);
	close(fd);
}

std::vector<Json> read_jsonl(const std::string &path) {
	std::vector<Json> recs;
	std::ifstream in(path);
	if(!in.good()) return recs;
	std::string line;
	while(std::getline(in, line)) {
		size_t b = line.find_first_not_of(" \t\r");
		if(b == std::string::npos) continue;
		try {
			recs.push_back(Json::parse(line));
		}
		catch(oxDNAException &) {
			// a torn last line from a killed process: ignore it, the work is redone
		}
	}
	return recs;
}

}
