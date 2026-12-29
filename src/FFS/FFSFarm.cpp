/**
 * @file    FFSFarm.cpp
 *
 * Wire protocol worker -> coordinator: one byte type ('R' record, 'D' task done, 'E' error text), a uint32 length and the
 * payload. A record payload is "<file>\n<json>". Coordinator -> worker: an int64 task index, -1 to quit.
 */
#include "FFSFarm.h"
#include "../Utilities/oxDNAException.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace oxffs {

namespace {

bool write_all(int fd, const void *buf, size_t n) {
	const char *p = (const char *) buf;
	while(n > 0) {
		ssize_t r = write(fd, p, n);
		if(r < 0 && errno == EINTR) continue;
		if(r <= 0) return false;
		p += r;
		n -= (size_t) r;
	}
	return true;
}

bool read_all(int fd, void *buf, size_t n) {
	char *p = (char *) buf;
	while(n > 0) {
		ssize_t r = read(fd, p, n);
		if(r < 0 && errno == EINTR) continue;
		if(r <= 0) return false;
		p += r;
		n -= (size_t) r;
	}
	return true;
}

bool send_message(int fd, char type, const std::string &payload) {
	std::string m;
	m.push_back(type);
	uint32_t len = (uint32_t) payload.size();
	m.append((const char *) &len, sizeof(len));
	m += payload;
	return write_all(fd, m.data(), m.size());
}

class PipeSink: public RecordSink {
public:
	explicit PipeSink(int fd) : _fd(fd) {}
	void emit(const std::string &file, const Json &rec) override {
		if(!send_message(_fd, 'R', file + "\n" + rec.dump())) {
			throw oxDNAException("FFS worker: the coordinator is gone");
		}
	}

private:
	int _fd;
};

class DirectSink: public RecordSink {
public:
	explicit DirectSink(const Farm::RecordFn &fn) : _fn(fn) {}
	void emit(const std::string &file, const Json &rec) override {
		_fn(file, rec);
	}

private:
	const Farm::RecordFn &_fn;
};

struct Worker {
	pid_t pid = -1;
	int to_fd = -1;
	int from_fd = -1;
	std::string buffer;
	bool busy = false;
	bool open = true;
};

[[noreturn]] void worker_main(int to_fd, int from_fd, const Farm::WorkFn &work) {
	prctl(PR_SET_PDEATHSIG, SIGKILL);
	PipeSink sink(from_fd);
	while(true) {
		long long task;
		if(!read_all(to_fd, &task, sizeof(task)) || task < 0) break;
		try {
			work((size_t) task, sink);
		}
		catch(std::exception &e) {
			send_message(from_fd, 'E', e.what());
			_exit(3);
		}
		if(!send_message(from_fd, 'D', "")) _exit(4);
	}
	_exit(0);
}

void stop_workers(std::vector<Worker> &ws, bool kill_them = true) {
	for(auto &w : ws) {
		if(kill_them && w.pid > 0) kill(w.pid, SIGKILL);
	}
	for(auto &w : ws) {
		if(w.to_fd >= 0) close(w.to_fd);
		if(w.from_fd >= 0) close(w.from_fd);
		if(w.pid > 0) waitpid(w.pid, nullptr, 0);
		w.pid = -1;
		w.to_fd = w.from_fd = -1;
	}
}

}

size_t Farm::run(int n_workers, size_t n_tasks, const WorkFn &work, const RecordFn &on_record, double deadline) {
	if(n_tasks == 0) return 0;
	if(n_workers <= 0) {
		DirectSink sink(on_record);
		size_t started = 0;
		for(size_t t = 0; t < n_tasks; t++) {
			if(deadline > 0. && wall_seconds() > deadline) break;
			work(t, sink);
			started++;
		}
		return started;
	}

	n_workers = (int) std::min((size_t) n_workers, n_tasks);
	fflush(stdout);
	fflush(stderr);
	std::vector<Worker> ws(n_workers);
	for(int i = 0; i < n_workers; i++) {
		int down[2], up[2];
		if(pipe(down) != 0 || pipe(up) != 0) {
			stop_workers(ws);
			throw oxDNAException("FFS farm: pipe() failed: %s", strerror(errno));
		}
		pid_t pid = fork();
		if(pid < 0) {
			stop_workers(ws);
			throw oxDNAException("FFS farm: fork() failed: %s", strerror(errno));
		}
		if(pid == 0) {
			close(down[1]);
			close(up[0]);
			// descriptors of the workers started before this one must not stay open here, or a dead coordinator would
			// never produce an end-of-file for them
			for(auto &o : ws) {
				if(o.to_fd >= 0) close(o.to_fd);
				if(o.from_fd >= 0) close(o.from_fd);
			}
			worker_main(down[0], up[1], work);
		}
		close(down[0]);
		close(up[1]);
		ws[i].pid = pid;
		ws[i].to_fd = down[1];
		ws[i].from_fd = up[0];
	}

	signal(SIGPIPE, SIG_IGN);
	size_t next = 0, finished = 0, started = 0;
	std::string error;
	auto dispatch = [&](Worker &w) {
		if(next < n_tasks && !(deadline > 0. && wall_seconds() > deadline)) {
			long long t = (long long) next++;
			started++;
			w.busy = write_all(w.to_fd, &t, sizeof(t));
		}
		else {
			long long quit = -1;
			write_all(w.to_fd, &quit, sizeof(quit));
			w.busy = false;
		}
	};
	for(auto &w : ws) dispatch(w);

	while(error.empty()) {
		std::vector<pollfd> pfds;
		std::vector<int> owner;
		for(size_t i = 0; i < ws.size(); i++) {
			if(ws[i].open) {
				pfds.push_back( { ws[i].from_fd, POLLIN, 0 });
				owner.push_back((int) i);
			}
		}
		if(pfds.empty()) break;
		int pr = poll(pfds.data(), pfds.size(), -1);
		if(pr < 0) {
			if(errno == EINTR) continue;
			error = std::string("poll failed: ") + strerror(errno);
			break;
		}
		for(size_t k = 0; k < pfds.size() && error.empty(); k++) {
			if(!(pfds[k].revents & (POLLIN | POLLHUP | POLLERR))) continue;
			Worker &w = ws[owner[k]];
			char buf[65536];
			ssize_t n = read(w.from_fd, buf, sizeof(buf));
			if(n < 0 && errno == EINTR) continue;
			if(n <= 0) {
				w.open = false;
				if(w.busy) error = "a worker process died while running a task (killed or crashed)";
				continue;
			}
			w.buffer.append(buf, (size_t) n);
			while(error.empty() && w.buffer.size() >= 5) {
				uint32_t len;
				memcpy(&len, w.buffer.data() + 1, sizeof(len));
				if(w.buffer.size() < 5 + (size_t) len) break;
				char type = w.buffer[0];
				std::string payload = w.buffer.substr(5, len);
				w.buffer.erase(0, 5 + (size_t) len);
				if(type == 'R') {
					size_t nl = payload.find('\n');
					try {
						on_record(payload.substr(0, nl), Json::parse(payload.substr(nl + 1)));
					}
					catch(std::exception &e) {
						error = e.what();
					}
				}
				else if(type == 'D') {
					finished++;
					dispatch(w);
				}
				else if(type == 'E') {
					error = "worker error: " + payload;
				}
			}
		}
	}
	if(!error.empty()) {
		stop_workers(ws);
		throw oxDNAException("FFS farm: %s", error.c_str());
	}
	// normal end: the workers got the quit message and leave on their own
	stop_workers(ws, false);
	(void) finished;
	return started;
}

}
